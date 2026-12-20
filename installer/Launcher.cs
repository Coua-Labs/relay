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
            string isolated = Environment.GetEnvironmentVariable("RELAY_INSTALL_ROOT") ?? Environment.GetEnvironmentVariable("SE315_INSTALL_ROOT");
            string appRoot = String.IsNullOrWhiteSpace(isolated)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Relay")
                : Path.GetFullPath(isolated);
            string root = Path.Combine(appRoot, "releases");
            bool uninstall = arguments.SequenceEqual(new[] {"--uninstall"});
            bool installOnly = arguments.SequenceEqual(new[] {"--install-only"});
            using (var mutex = new Mutex(false, @"Local\Relay-release-" + Regex.Replace(Environment.UserName, @"\W", "_")))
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
                        string installed = Path.Combine(release, "Relay-Setup.exe");
                        if (uninstall)
                        {
                            if (String.Equals(executable, installed, StringComparison.OrdinalIgnoreCase))
                                throw new InvalidOperationException("Run --uninstall from the downloaded installer outside the installation folder.");
                            if (Directory.Exists(release))
                            {
                                RejectLinks(appRoot);
                                RejectLinks(root);
                                CheckTree(release);
                                if (!File.Exists(installed) || !File.Exists(Path.Combine(release, "release.json")))
                                    throw new InvalidOperationException("The selected directory does not contain a complete installation.");
                                Directory.Delete(release, true);
                            }
                            if (String.IsNullOrWhiteSpace(isolated)) Shortcut(installed, true);
                            CliShim(appRoot, release, true);
                            return 0;
                        }
                        if (!Directory.Exists(release))
                        {
                            string stage = release + "." + Guid.NewGuid().ToString("N") + ".tmp";
                            Directory.CreateDirectory(stage);
                            try
                            {
                                payload.Position = 0;
                                using (var zip = new ZipArchive(payload, ZipArchiveMode.Read))
                                {
                                    long bytes = zip.Entries.Sum(entry => entry.Length) + new FileInfo(executable).Length;
                                    if (new DriveInfo(Path.GetPathRoot(stage)).AvailableFreeSpace < bytes + 1024 * 1024)
                                        throw new InvalidOperationException("Free space in the installation volume before extracting Relay.");
                                    zip.ExtractToDirectory(stage);
                                }
                                File.Copy(executable, Path.Combine(stage, "Relay-Setup.exe"));
                                Directory.Move(stage, release);
                            }
                            finally
                            {
                                if (Directory.Exists(stage)) Directory.Delete(stage, true);
                            }
                        }
                        if (!File.Exists(installed) || !File.Exists(Path.Combine(release, "python", "python.exe")))
                            throw new InvalidOperationException("The installed files are incomplete. Use the downloaded installer to inspect this release.");
                        if (String.IsNullOrWhiteSpace(isolated)) Shortcut(installed, false);
                        CliShim(appRoot, release, false);
                        if (installOnly) return 0;
                        executable = installed;
                    }
                }
                finally { mutex.ReleaseMutex(); }
            }
            string home = Path.GetDirectoryName(executable);
            string first = arguments.Length > 0 ? arguments[0] : "";
            string[] cliCommands = {"--json", "--state-dir", "--version", "-V", "doctor", "ui", "status", "devices", "jobs", "runtime", "-h", "--help"};
            string script = graphical ? "gui.py" : (cliCommands.Contains(first) ? "cli.py" : "relay_host.py");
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
                    Report("Relay could not open. Check free space or reopen the installed shortcut.", true);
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
            Report("Relay could not open. Check free space and read permissions in Local AppData, then reopen the download.", graphical);
            return 1;
        }
    }

    static void Report(string message, bool graphical)
    {
        if (graphical) System.Windows.Forms.MessageBox.Show(message, "Relay");
        else Console.Error.WriteLine(message);
    }

    static void RejectLinks(string path)
    {
        if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            throw new InvalidOperationException("Uninstall requires an installation without junctions or symbolic links.");
    }

    static void CheckTree(string path)
    {
        RejectLinks(path);
        foreach (string entry in Directory.EnumerateFileSystemEntries(path))
        {
            RejectLinks(entry);
            if (Directory.Exists(entry)) CheckTree(entry);
        }
    }

    static void Shortcut(string executable, bool remove)
    {
        string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        Directory.CreateDirectory(programs);
        string path = Path.Combine(programs, "Relay GPU Training.lnk");
        if (remove && !File.Exists(path)) return;
        var shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic shortcut = ((dynamic)shell).CreateShortcut(path);
        if (remove)
        {
            if (String.Equals((string)shortcut.TargetPath, executable, StringComparison.OrdinalIgnoreCase)) File.Delete(path);
            return;
        }
        if (shortcut.TargetPath != executable)
        {
            shortcut.TargetPath = executable;
            shortcut.WorkingDirectory = Path.GetDirectoryName(executable);
            shortcut.Description = "Set up or start Relay GPU training";
            shortcut.Save();
        }
    }

    static void CliShim(string appRoot, string release, bool remove)
    {
        string binDir = Path.Combine(appRoot, "bin");
        string shim = Path.Combine(binDir, "relay.cmd");
        if (remove)
        {
            if (File.Exists(shim) && File.ReadAllText(shim).Contains(release)) File.Delete(shim);
            return;
        }
        Directory.CreateDirectory(binDir);
        string content = "@echo off\r\n\"" + Path.Combine(release, "python", "python.exe") + "\" -X utf8 -u \"" + Path.Combine(release, "cli.py") + "\" %*\r\n";
        File.WriteAllText(shim, content);
    }

    static string Quote(string value)
    {
        string escaped = Regex.Replace(value, @"(\\*)""", "$1$1\\\"");
        return "\"" + Regex.Replace(escaped, @"(\\+)$", "$1$1") + "\"";
    }
}
