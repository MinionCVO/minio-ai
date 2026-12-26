using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;

namespace MinioWeb
{
    class Program
    {
        static int Main(string[] args)
        {
            try { Console.OutputEncoding = Encoding.UTF8; } catch (Exception) { }

            string dir = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(dir, "python", "python.exe");
            string script = Path.Combine(dir, "web_server.py");
            if (!File.Exists(python))
            {
                Console.WriteLine("Не найден встроенный Python: " + python);
                return 1;
            }
            if (!File.Exists(script))
            {
                Console.WriteLine("Не найден web_server.py: " + script);
                return 1;
            }

            int port = 8080;
            bool noBrowser = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--port" && i + 1 < args.Length)
                {
                    int p;
                    if (int.TryParse(args[++i], out p) && p > 0 && p < 65536) port = p;
                }
                else if (args[i] == "--no-browser")
                {
                    noBrowser = true;
                }
            }
            string url = "http://127.0.0.1:" + port + "/";

            if (ServerAlive(url + "api/status"))
            {
                Console.WriteLine("Minio AI Web уже запущен: " + url);
                if (!noBrowser) OpenBrowser(url);
                return 0;
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = python;
            psi.Arguments = "-X utf8 \"" + script + "\" --port " + port;
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = false;
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["OMP_NUM_THREADS"] = "8";
            psi.EnvironmentVariables["OPENBLAS_NUM_THREADS"] = "8";

            Process proc = new Process();
            proc.StartInfo = psi;
            try
            {
                proc.Start();
            }
            catch (Exception ex)
            {
                Console.WriteLine("Не удалось запустить Python: " + ex.Message);
                return 1;
            }

            Console.WriteLine("Запускаю Minio AI Web на " + url + " ...");
            bool ok = false;
            for (int i = 0; i < 160; i++)
            {
                if (proc.HasExited) break;
                if (ServerAlive(url + "api/status"))
                {
                    ok = true;
                    break;
                }
                Thread.Sleep(500);
            }
            if (!ok)
            {
                Console.WriteLine("Сервер не поднялся за 80 секунд (Python " + (proc.HasExited ? "завершился с кодом " + proc.ExitCode.ToString() : "ещё работает") + ").");
                return 1;
            }

            Console.WriteLine("Готово! Открываю браузер: " + url);
            Console.WriteLine("Не закрывай это окно, пока пользуешься Minio AI. Ctrl+C — остановить сервер.");
            if (!noBrowser) OpenBrowser(url);

            Console.CancelKeyPress += delegate(object sender, ConsoleCancelEventArgs e)
            {
                try { if (!proc.HasExited) proc.Kill(); } catch (Exception) { }
            };
            try { proc.WaitForExit(); } catch (Exception) { }
            return proc.ExitCode;
        }

        static bool ServerAlive(string url)
        {
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(url);
                req.Proxy = null;
                req.Timeout = 1500;
                req.ReadWriteTimeout = 1500;
                req.KeepAlive = false;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                {
                    return resp.StatusCode == HttpStatusCode.OK;
                }
            }
            catch (Exception)
            {
                return false;
            }
        }

        static void OpenBrowser(string url)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(url);
                psi.UseShellExecute = true;
                Process.Start(psi);
            }
            catch (Exception ex)
            {
                Console.WriteLine("Не удалось открыть браузер: " + ex.Message + ". Открой вручную: " + url);
            }
        }
    }
}
