using System;
using System.IO;
using System.Text;
using System.Diagnostics;
using System.Reflection;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Windows.Forms;
using System.Threading;
using System.Collections.Generic;
using Microsoft.Win32;

[assembly: AssemblyCompany("Sohel Yousef")]
[assembly: AssemblyProduct("ZIMAM Desktop")]
[assembly: AssemblyCopyright("Copyright © 2026 Sohel Yousef. Third-party components retain their own terms.")]
[assembly: AssemblyFileVersion("2.2.1.0")]
[assembly: AssemblyVersion("2.2.1.0")]

static class Host {
    internal const string Version = "2.2.1";
    internal const string AppName = "ZIMAM Desktop";
    internal const string Key = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\ZIMAM-Desktop-221";
    internal static readonly string Local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    internal static readonly string Root = Path.Combine(Local, "Programs", "ZIMAM", Version);
    internal static readonly string Installed = Path.Combine(Root, "ZIMAM.exe");
    internal static readonly string Own = Assembly.GetExecutingAssembly().Location;
    internal static readonly string[] Links = new[] { Environment.SpecialFolder.Programs, Environment.SpecialFolder.DesktopDirectory }
        .Select(s => Path.Combine(Environment.GetFolderPath(s), AppName + ".lnk")).ToArray();
    internal static string Quote(string s) { return "\"" + s + "\""; }
    internal static string Digest(Stream s) {
        using (var hash = SHA256.Create()) return BitConverter.ToString(hash.ComputeHash(s)).Replace("-","").ToLowerInvariant();
    }
    internal static string Digest(string f) { using(var s = File.OpenRead(f)) return Digest(s); }
    internal static ProcessStartInfo Python(string root, bool gui, string args) {
        string rt = Path.Combine(root, "rt");
        var p = new ProcessStartInfo(Path.Combine(rt, gui ? "pythonw.exe" : "python.exe"), "-I -B -X utf8 " + args) {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true
        };
        var e = p.EnvironmentVariables;
        foreach (string k in new[]{"PYTHONHOME","PYTHONPATH","PYTHONSTARTUP","PYTHONINSPECT","QT_PLUGIN_PATH",
            "QT_QPA_PLATFORM_PLUGIN_PATH","QML2_IMPORT_PATH","QT_QPA_PLATFORM","QT_QPA_PLATFORMTHEME","QT_STYLE_OVERRIDE",
            "QT_QPA_GENERIC_PLUGINS","QT_PLUGIN_PATH_5","QTWEBENGINEPROCESS_PATH","QT_LOGGING_CONF","PYTHONUSERBASE"})
            e.Remove(k);
        e["PATH"] = rt + ";" + Environment.SystemDirectory + ";" + Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        e["YOLO_OFFLINE"] = "true";
        e["YOLO_AUTOINSTALL"] = "false";
        e["HF_HUB_OFFLINE"] = "1";
        return p;
    }
    internal static bool IsLink(string path) {
        return (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0;
    }
    internal static void PlainDir(string dir) {
        Directory.CreateDirectory(dir);
        if (IsLink(dir)) throw new IOException("Choose a local directory without links.");
    }
    internal static void Link(string path, bool remove) {
        if (String.IsNullOrEmpty(Path.GetDirectoryName(path))) return;
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic link = shell.CreateShortcut(path);
        if (File.Exists(path) && !String.Equals((string)link.TargetPath, Installed, StringComparison.OrdinalIgnoreCase)) return;
        if (remove) {
            if (File.Exists(path)) File.Delete(path);
            return;
        }
        link.TargetPath = Installed;
        link.WorkingDirectory = Root;
        link.Arguments = "";
        link.Description = "ZIMAM  |  Athar  ·  Sadeem  ·  Yamm";
        link.IconLocation = Installed + ",0";
        link.Save();
    }
    internal static void Register(bool desktop) {
        using (var k = Registry.CurrentUser.CreateSubKey(Key)) {
            k.SetValue("DisplayName",AppName);
            k.SetValue("DisplayVersion",Version);
            k.SetValue("Publisher","Sohel Yousef");
            k.SetValue("DisplayIcon",Installed);
            k.SetValue("InstallLocation",Root);
            k.SetValue("UninstallString",Quote(Installed)+" --uninstall");
            k.SetValue("URLInfoAbout","https://github.com/SohelYousef/zimam");
            k.SetValue("NoModify",1);
            k.SetValue("NoRepair",1);
        }
        Link(Links[0],false);
        if (desktop) Link(Links[1],false);
    }
}
