#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minio AI — обновление на месте (in-place update) без переустановки.

Скачивает только изменившиеся файлы программы с GitHub и заменяет их в папке
Minio AI. Личные данные, модели и окружение никогда не затрагиваются:
  chat_memory.json, web_chats.json, web_cache.json, chat_memory,
  модели (models/, out*/), data/, python/, pylib/, .git/, update_state.json.

Примеры:
  python updater.py                 # проверить и обновить
  python updater.py --check         # только проверить, ничего не менять
  python updater.py --source DIR    # обновиться из локальной папки (для тестов)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
APP_VERSION = "2.2.0"
DEFAULT_REPO = "MinionCVO/minio-ai"
DEFAULT_BRANCH = "main"

# Что обновляем: только файлы приложения. Всё остальное не трогаем.
ALLOWED_FILES = {
    "web_server.py", "llm_backend.py", "image_backend.py", "chat.py", "net_skills.py", "vision_skills.py",
    "online_learn.py", "minio.py", "bpe.py", "updater.py",
    "MinioWeb.cs", "MinioWeb.exe", "README.md", "HISTORY_88M.md",
    "minio_web.bat", "chat.bat", "minio.bat", "MinioUpdate.bat", "MinioPublic.bat", "MinioPublic.ps1",
}
ALLOWED_DIRS = ("web/", "docs/", ".github/")
PROTECTED_TOP = {
    "chat_memory.json", "web_chats.json", "web_cache.json", "update_state.json",
    "models", "data", "python", "pylib", ".git", "out", "out_images",
    "out_chat", "out_chat_100m", "out_chat_big", "out_chat_bpe_mix", "out_chat_char",
    "runtime",
}


def is_protected(path):
    p = path.replace("\\", "/").lstrip("./")
    first = p.split("/", 1)[0]
    if first in PROTECTED_TOP or first.startswith("out_"):
        return True
    low = p.lower()
    return low.endswith((".pt", ".pth", ".onnx", ".json")) and not (
        p.startswith("docs/") or p.startswith("web/") or p.startswith(".github/")
    ) or low.endswith(("chat_memory.json", "web_chats.json", "web_cache.json", "update_state.json"))


def is_allowed(path):
    p = path.replace("\\", "/")
    if not p or p.startswith("/") or ".." in p.split("/") or ":" in p:
        return False
    if is_protected(p):
        return False
    if p in ALLOWED_FILES:
        return True
    return any(p.startswith(d) for d in ALLOWED_DIRS)


def git_blob_sha(data):
    h = hashlib.sha1()
    h.update(("blob %d\0" % len(data)).encode("ascii"))
    h.update(data)
    return h.hexdigest()


def file_sha(path):
    h = hashlib.sha1()
    size = os.path.getsize(path)
    h.update(("blob %d\0" % size).encode("ascii"))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def default_backup_root():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "MinioAI", "update_backups")


def api_headers(token):
    h = {
        "User-Agent": "MinioAI-Updater/" + APP_VERSION,
        "Accept": "application/vnd.github+json",
    }
    if token:
        h["Authorization"] = "Bearer " + token
    return h


def github_get(url, token, timeout=30):
    req = urllib.request.Request(url, headers=api_headers(token))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_remote_plan_api(repo, branch, token):
    """Вернуть (commit_sha, [(path, blob_sha)]), используя GitHub API."""
    commit_url = f"https://api.github.com/repos/{repo}/commits/{urllib.parse.quote(branch)}"
    commit = json.loads(github_get(commit_url, token).decode("utf-8", "replace"))
    commit_sha = str(commit.get("sha") or "")
    tree_sha = str(((commit.get("commit") or {}).get("tree") or {}).get("sha") or "")
    if not tree_sha:
        raise RuntimeError("GitHub не вернул sha дерева коммита")
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/{tree_sha}?recursive=1"
    tree = json.loads(github_get(tree_url, token).decode("utf-8", "replace"))
    if tree.get("truncated"):
        print("  [!] дерево репозитория усечено GitHub — обновятся только попавшие в список файлы")
    items = []
    for node in tree.get("tree") or []:
        if node.get("type") != "blob":
            continue
        path = str(node.get("path") or "")
        if is_allowed(path):
            items.append((path, str(node.get("sha") or "")))
    items.sort()
    return commit_sha, items


def fetch_remote_plan_dir(src_dir):
    items = []
    root = os.path.abspath(src_dir)
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (".git", "python", "pylib", "models", "data", "__pycache__", "node_modules")]
        for name in files:
            full = os.path.join(base, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if not is_allowed(rel):
                continue
            items.append((rel, file_sha(full)))
    items.sort()
    return items


def download_raw(repo, branch, path, token):
    # raw.githubusercontent.com не требует токен; для приватных репозиториев
    # используем API-эндпоинт contents с Accept: application/vnd.github.raw.
    if token:
        url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(path)}?ref={urllib.parse.quote(branch)}"
        req = urllib.request.Request(url, headers={**api_headers(token), "Accept": "application/vnd.github.raw"})
    else:
        url = f"https://raw.githubusercontent.com/{repo}/{urllib.parse.quote(branch)}/{urllib.parse.quote(path)}"
        req = urllib.request.Request(url, headers={"User-Agent": "MinioAI-Updater/" + APP_VERSION})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def backup_file(target, backup_root, rel, path):
    dest = os.path.join(backup_root, *rel.split("/"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(path, dest)


def apply_updates(target, items, fetch_data, backup_root, check_only=False, max_backup_mb=300):
    changed = []
    added = []
    skipped = 0
    backed_bytes = 0
    backup_enabled = bool(backup_root) and not check_only
    errors = []
    for rel, remote_sha in items:
        local = os.path.join(target, *rel.split("/"))
        if os.path.isfile(local):
            try:
                if file_sha(local) == remote_sha:
                    skipped += 1
                    continue
            except OSError as e:
                errors.append(f"{rel}: не удалось прочитать локальный файл ({e})")
                continue
        exists = os.path.isfile(local)
        if check_only:
            (changed if exists else added).append(rel)
            continue
        try:
            data = fetch_data(rel)
            if git_blob_sha(data) != remote_sha:
                errors.append(f"{rel}: контрольная сумма скачанного файла не совпала")
                continue
            if exists and backup_enabled:
                size = os.path.getsize(local)
                if backed_bytes + size <= max_backup_mb * 1024 * 1024:
                    try:
                        backup_file(target, backup_root, rel, local)
                        backed_bytes += size
                    except OSError:
                        pass
            os.makedirs(os.path.dirname(local), exist_ok=True)
            tmp = local + ".minio_update_tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, local)
            (changed if exists else added).append(rel)
        except PermissionError as e:
            errors.append(f"{rel}: нет доступа для записи ({e}). Закрой MinioWeb.exe и повтори.")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{rel}: {type(e).__name__}: {e}")
    return changed, added, skipped, errors


def write_state(target, commit, changed_count, source=""):
    state_path = os.path.join(target, "update_state.json")
    old = {}
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            old = json.load(f)
    except Exception:
        old = {}
    state = {
        "commit": commit or old.get("commit") or "",
        "version": APP_VERSION,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files_updated": changed_count,
        "source": source or old.get("source") or "github",
    }
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, state_path)


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    p = argparse.ArgumentParser(description="Minio AI — обновление на месте с сохранением данных")
    p.add_argument("--check", action="store_true", help="только проверить наличие обновлений")
    p.add_argument("--repo", default=DEFAULT_REPO, help="репозиторий GitHub (owner/name)")
    p.add_argument("--branch", default=DEFAULT_BRANCH, help="ветка (по умолчанию main)")
    p.add_argument("--token", default=os.environ.get("MINIO_GITHUB_TOKEN", ""), help="токен GitHub (необязательно)")
    p.add_argument("--target", default=HERE, help="папка Minio AI (по умолчанию папка скрипта)")
    p.add_argument("--source", default="", help="обновиться из локальной папки вместо GitHub (для тестов)")
    p.add_argument("--commit", default="", help="sha коммита для --source")
    p.add_argument("--no-backup", action="store_true", help="не делать резервную копию заменяемых файлов")
    args = p.parse_args(argv)

    target = os.path.abspath(args.target)
    if not os.path.isdir(target):
        print(f"Папка Minio AI не найдена: {target}")
        return 1
    backup_root = None if args.no_backup else os.path.join(default_backup_root(), time.strftime("%Y%m%d-%H%M%S"))

    print("=" * 66)
    print(f"Minio AI Updater {APP_VERSION} — обновление на месте")
    print("=" * 66)
    if args.source:
        print(f"Источник: локальная папка {os.path.abspath(args.source)}")
        try:
            items = fetch_remote_plan_dir(args.source)
        except Exception as e:  # noqa: BLE001
            print(f"Не удалось прочитать источник: {e}")
            return 1
        commit = args.commit
        def read_source(rel, _root=os.path.abspath(args.source)):
            with open(os.path.join(_root, *rel.split("/")), "rb") as f:
                return f.read()
        fetch_data = read_source
        source_label = "local"
    else:
        print(f"Источник: https://github.com/{args.repo} ({args.branch})")
        try:
            commit, items = fetch_remote_plan_api(args.repo, args.branch, args.token)
        except urllib.error.HTTPError as e:
            hint = ""
            if e.code == 403:
                hint = " Похоже, исчерпан лимит запросов GitHub API — попробуй позже или задай MINIO_GITHUB_TOKEN."
            elif e.code == 404:
                hint = " Проверь имя репозитория и ветку."
            print(f"GitHub API ответил HTTP {e.code}.{hint}")
            return 2
        except Exception as e:  # noqa: BLE001
            print(f"Не удалось связаться с GitHub: {type(e).__name__}: {e}")
            print("Проверь интернет и повтори запуск MinioUpdate.bat.")
            return 2
        fetch_data = lambda rel: download_raw(args.repo, args.branch, rel, args.token)
        source_label = "github"

    print(f"Файлов программы в репозитории: {len(items)}")
    if commit:
        print(f"Коммит: {commit[:12]}")
    changed, added, skipped, errors = apply_updates(
        target, items, fetch_data, backup_root, check_only=args.check
    )

    def show(title, arr):
        if not arr:
            return
        print(f"{title} ({len(arr)}):")
        for rel in arr[:25]:
            print("  " + rel)
        if len(arr) > 25:
            print(f"  … и ещё {len(arr) - 25}")

    if args.check:
        if not changed and not added:
            print("Обновлений нет — установлена последняя версия файлов программы.")
        else:
            show("Будут обновлены", changed)
            show("Будут добавлены", added)
        print(f"Без изменений: {skipped}")
        if errors:
            print("Ошибки:")
            for e in errors[:10]:
                print("  " + e)
            return 1
        return 0

    show("Обновлено", changed)
    show("Добавлено", added)
    print(f"Без изменений: {skipped}")
    if backup_root and (changed or added) and os.path.isdir(backup_root):
        print(f"Резервная копия заменённых файлов: {backup_root}")
    if errors:
        print("Ошибки (остальные файлы обновлены):")
        for e in errors[:15]:
            print("  " + e)
    if changed or added:
        try:
            write_state(target, commit, len(changed) + len(added), source_label)
        except OSError as e:
            print(f"[!] Не удалось записать update_state.json: {e}")
    print("-" * 66)
    if not changed and not added and not errors:
        print("У тебя уже последняя версия Minio AI.")
    else:
        print("Готово! Твои данные не тронуты: чаты, память, настройки, архив и модели")
        print("остались на месте. Если Minio AI Web был запущен — закрой его и")
        print("запусти MinioWeb.exe заново, чтобы загрузить обновлённый код.")
    if errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
