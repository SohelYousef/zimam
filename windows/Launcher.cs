using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
using System.Linq;
using System.Threading;
using Microsoft.Win32;

static class Launcher {
    static bool Confirm(string text) {
        return MessageBox.Show(text, Host.AppName, MessageBoxButtons.YesNo, MessageBoxIcon.Question,
            MessageBoxDefaultButton.Button2) == DialogResult.Yes;
    }
    static void Uninstall() {
        // Only remove unmodified installed files listed in the receipt. Leave local data alone.
        if (!Confirm("Remove ZIMAM Desktop 2.2.1 for this account?\nClose ZIMAM first. Personal settings will be kept.\n\nإزالة زمام لهذا الحساب؟ أغلق البرنامج أولاً. ستبقى الإعدادات الشخصية.")) return;
        string root = Host.Root + Path.DirectorySeparatorChar;
        if (!Directory.Exists(root) || Host.IsLink(root) || Host.IsLink(Path.GetDirectoryName(Host.Root))) return;
        string receipt = Path.Combine(root,"receipt.txt");
        var files = File.ReadAllLines(receipt);
        if (files.Length < 100 || !files.Contains(Host.Digest(Host.Own)+"  ZIMAM.exe")) throw new IOException("Unrecognized installation.");
        var dirs = new System.Collections.Generic.HashSet<string>();
        foreach(string row in files.OrderBy(row=>row.EndsWith("  ZIMAM.exe") ? 1 : 0)) {
            if (row.Length <= 66) continue;
            string rel = row.Substring(66);
            if (rel.Contains(":") || rel.Contains("/") || rel.Contains("..") || Path.IsPathRooted(rel)) continue;
            if (!(rel.StartsWith(@"app\") || rel.StartsWith(@"rt\") || new[]{"ZIMAM.exe","desktop.py","stage.py","packages.tsv"}.Contains(rel))) continue;
            string full = Path.GetFullPath(Path.Combine(root,rel));
            if (!full.StartsWith(root, StringComparison.OrdinalIgnoreCase) || !File.Exists(full)) continue;
            bool skip = Host.IsLink(full);
            for (string d=Path.GetDirectoryName(full); d.Length>=root.Length; d=Path.GetDirectoryName(d)) {
                if (Host.IsLink(d)) { skip=true; break; }
            }
            if (skip || Host.Digest(full)!=row.Substring(0,64)) continue;
            File.Delete(full);
            for (string d=Path.GetDirectoryName(full); d.Length>=root.Length; d=Path.GetDirectoryName(d)) dirs.Add(d);
        }
        foreach(string d in dirs.OrderByDescending(x=>x.Length))
            if (!Directory.EnumerateFileSystemEntries(d).Any()) Directory.Delete(d);
        foreach (string l in Host.Links) Host.Link(l,true);
        using (var k=Registry.CurrentUser.OpenSubKey(Host.Key))
            if (k!=null && (string)k.GetValue("InstallLocation")==Host.Root) Registry.CurrentUser.DeleteSubKey(Host.Key,false);
        File.Delete(receipt);
        if (!Directory.EnumerateFileSystemEntries(root).Any()) Directory.Delete(root);
        else {
            // Preserve changed files and profile caches, leaving the version path free for reinstall.
            string parent=Path.GetDirectoryName(Host.Root);
            string saved=Path.Combine(parent,"Saved-2.2.1-"+Guid.NewGuid().ToString("N"));
            if (Path.GetDirectoryName(Path.GetFullPath(saved))!=parent || Host.IsLink(Host.Root) || Host.IsLink(parent))
                throw new IOException("Unexpected installation folder.");
            Directory.Move(Host.Root,saved);
        }
        MessageBox.Show("ZIMAM Desktop was removed.\nتمت إزالة البرنامج.", Host.AppName);
    }
    [STAThread] static int Main(string[] args) {
        try {
            if (args.Length==1 && args[0]=="--remove-confirmed-by-dialog") { Uninstall(); return 0; }
            if (args.Length==1 && args[0]=="--uninstall") {
                if (!String.Equals(Host.Own,Host.Installed,StringComparison.OrdinalIgnoreCase)) return 2;
                string file = Path.Combine(Path.GetTempPath(),"ZIMAM-Uninstall-"+Guid.NewGuid().ToString("N")+".exe");
                File.Copy(Host.Own,file,false);
                Process.Start(new ProcessStartInfo(file,"--remove-confirmed-by-dialog"){UseShellExecute=false,WorkingDirectory=Path.GetTempPath()});
                return 0;
            }
            string root=Path.GetDirectoryName(Host.Own);
            var p=Host.Python(root,true,"desktop.py");
            using (var child=Process.Start(p)) {
                child.WaitForExit();
                if (child.ExitCode!=0) throw new InvalidOperationException("The private runtime returned " + child.ExitCode);
            }
            return 0;
        } catch (Exception e) {
            MessageBox.Show("ZIMAM Desktop\n"+e.Message, Host.AppName,MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
