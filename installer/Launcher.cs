using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading;

static class Launcher
{
    [DllImport("kernel32.dll")]
    static extern bool AttachConsole(int processId);

    static int Main(string[] arguments)
    {
        bool graphical = arguments.Length == 0 || arguments.Contains("--gui");
        if (!graphical)
        {
            AttachConsole(-1);
            Console.OutputEncoding = System.Text.Encoding.UTF8;
            Console.CancelKeyPress += (sender, e) => e.Cancel = true;
        }
        try
        {
            if (!Environment.Is64BitOperatingSystem ||
                (Environment.GetEnvironmentVariable("PROCESSOR_ARCHITEW6432") ??
                 Environment.GetEnvironmentVariable("PROCESSOR_ARCHITECTURE")) != "AMD64")
                throw new InvalidOperationException("This launcher requires an x64 Windows PC.");
            string executable = Assembly.GetExecutingAssembly().Location;
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "SE315", "releases");
            using (var mutex = new Mutex(false, @"Local\SE315-release-" + Regex.Replace(Environment.UserName, @"\W", "_")))
            {
                try { mutex.WaitOne(); }
                catch (AbandonedMutexException) { }
                try
                {
                    using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
                    using (var sha = SHA256.Create())
                    {
                        string id = BitConverter.ToString(sha.ComputeHash(payload)).Replace("-", "").Substring(0, 24);
                        string release = Path.Combine(root, id);
                        string installed = Path.Combine(release, "SE315-Setup.exe");
                        if (!Directory.Exists(release))
                        {
                            string stage = release + "." + Guid.NewGuid().ToString("N") + ".tmp";
                            Directory.CreateDirectory(stage);
                            try
                            {
                                payload.Position = 0;
                                using (var zip = new ZipArchive(payload, ZipArchiveMode.Read))
                                    zip.ExtractToDirectory(stage);
                                File.Copy(executable, Path.Combine(stage, "SE315-Setup.exe"));
                                Directory.Move(stage, release);
                            }
                            finally
                            {
                                if (Directory.Exists(stage)) Directory.Delete(stage, true);
                            }
                        }
                        Shortcut(installed);
                        executable = installed;
                    }
                }
                finally { mutex.ReleaseMutex(); }
            }
            string home = Path.GetDirectoryName(executable);
            string script = graphical ? "gui.py" : "se315.py";
            var info = new ProcessStartInfo(Path.Combine(home, "python", "python.exe"),
                "-X utf8 -u " + Quote(Path.Combine(home, script)) + " " + string.Join(" ", arguments.Select(Quote)));
            info.UseShellExecute = false;
            info.CreateNoWindow = graphical;
            info.RedirectStandardError = graphical;
            using (Process process = Process.Start(info))
            {
                if (graphical) process.StandardError.ReadToEnd();
                process.WaitForExit();
                if (graphical && process.ExitCode != 0)
                    Report("SE-315 could not open. Check free space or reopen the installed shortcut.", true);
                return process.ExitCode;
            }
        }
        catch (InvalidOperationException error)
        {
            Report(error.Message, graphical);
            return 1;
        }
        catch (Exception)
        {
            Report("SE-315 could not open. Check free space and read permissions in Local AppData, then reopen the download.", graphical);
            return 1;
        }
    }

    static void Report(string message, bool graphical)
    {
        if (graphical) System.Windows.Forms.MessageBox.Show(message, "SE-315");
        else Console.Error.WriteLine(message);
    }

    static void Shortcut(string executable)
    {
        string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        Directory.CreateDirectory(programs);
        var shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic shortcut = ((dynamic)shell).CreateShortcut(Path.Combine(programs, "SE-315.lnk"));
        if (shortcut.TargetPath != executable)
        {
            shortcut.TargetPath = executable;
            shortcut.WorkingDirectory = Path.GetDirectoryName(executable);
            shortcut.Description = "Set up or start SE-315 GPU training";
            shortcut.Save();
        }
    }

    static string Quote(string value)
    {
        string escaped = Regex.Replace(value, @"(\\*)""", "$1$1\\\"");
        return "\"" + Regex.Replace(escaped, @"(\\+)$", "$1$1") + "\"";
    }
}
