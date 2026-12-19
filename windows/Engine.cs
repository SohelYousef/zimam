using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Diagnostics;
using System.Threading;
using System.Net;
using System.Text;
using System.Collections.Generic;
using System.Windows.Forms;

sealed class Package {
    public string Name, Kind, Sha, Url;
    public long Size, Offset;
    public Package(string line) {
        string[] fields=line.Split('\t');
        Kind=fields[0]; Name=fields[1]; Size=Int64.Parse(fields[2]); Sha=fields[3]; Url=fields[4];
    }
}
sealed class Engine {
    public static readonly string Work=Path.Combine(Host.Local,"ZIMAM Setup",Host.Version);
    public static readonly string Log=Path.Combine(Work,"setup.log");
    const string Marker="ZIMAM-OFFLINE-221";
    readonly Package[] items;
    public readonly bool Offline;
    public volatile bool Cancel;
    readonly Action<int,string,string> report;
    readonly string cache;
    long total, done;
    int lastTick;
    public static Stream Resource(string name) { return Assembly.GetExecutingAssembly().GetManifestResourceStream(name); }
    static void WriteResource(string dir,string name) {
        using (var src=Resource(name))
        using (var f=new FileStream(Path.Combine(dir,name),FileMode.CreateNew,FileAccess.Write)) src.CopyTo(f);
    }
    public Engine(Action<int,string,string> progress,string cacheDir=null) {
        cache=cacheDir ?? Path.Combine(Work,"cache");
        report=progress;
        using(var reader=new StreamReader(Resource("packages.tsv")))
            items=reader.ReadToEnd().Split(new[]{'\n','\r'},StringSplitOptions.RemoveEmptyEntries).Select(x=>new Package(x)).ToArray();
        using(var f=File.OpenRead(Host.Own)) {
            long pos=f.Length-Marker.Length;
            f.Position=pos;
            var bytes=new byte[Marker.Length];
            f.Read(bytes,0,bytes.Length);
            Offline=Encoding.ASCII.GetString(bytes)==Marker;
            if(Offline) {
                pos-=items.Sum(x=>x.Size);
                if(pos<1024) throw new InvalidDataException("Incomplete installer.");
                foreach (var pkg in items) { pkg.Offset=pos; pos+=pkg.Size; }
            }
        }
    }
    void Status(Package p,long current,bool force=false) {
        if (Cancel) throw new OperationCanceledException();
        int tick=Environment.TickCount;
        if(!force && unchecked(tick-lastTick)<150 && unchecked(tick-lastTick)>=0) return;
        lastTick=tick;
        long count=done+current;
        report((int)(count*68/total),p.Name,String.Format("{0:0.0} / {1:0.0} MB",count/1000000.0,total/1000000.0));
    }
    void Read(Stream input,Package pkg,FileStream file) {
        byte[] buffer=new byte[131072];
        while(file.Length<pkg.Size) {
            Status(pkg,file.Length);
            int n=input.Read(buffer,0,(int)Math.Min(buffer.Length,pkg.Size-file.Length));
            if(n<=0) throw new EndOfStreamException(pkg.Name);
            file.Write(buffer,0,n);
        }
    }
    void Fetch(Package pkg,FileStream file) {
        string url=pkg.Url;
        for(int hops=0;hops<8;hops++) {
            var uri=new Uri(url);
            if(uri.Scheme!=Uri.UriSchemeHttps || !uri.IsDefaultPort || uri.UserInfo.Length!=0)
                throw new InvalidDataException("Expected HTTPS.");
            var req=(HttpWebRequest)WebRequest.Create(uri);
            req.Timeout=60000; req.ReadWriteTimeout=60000;
            req.AllowAutoRedirect=false;
            req.UserAgent="ZIMAM-Desktop-Setup/2.2.1";
            req.Headers["Accept-Encoding"]="identity";
            if(file.Length>0) req.AddRange(file.Length);
            using(var answer=(HttpWebResponse)req.GetResponse()) {
                int status=(int)answer.StatusCode;
                if(status==301 || status==302 || status==307 || status==308 || status==303) {
                    url=new Uri(uri,answer.Headers["Location"]).AbsoluteUri;
                    continue;
                }
                if(status==200) file.SetLength(0);
                else if(status!=206 || !(answer.Headers["Content-Range"]??"").StartsWith("bytes "+file.Length+"-"))
                    throw new InvalidDataException("Invalid range: "+pkg.Name);
                if(answer.ContentLength>pkg.Size-file.Length) throw new InvalidDataException("Size: "+pkg.Name);
                file.Position=file.Length;
                using(var s=answer.GetResponseStream()) Read(s,pkg,file);
                return;
            }
        }
        throw new IOException("Too many redirects for "+pkg.Name);
    }
    string Acquire(Package pkg) {
        Status(pkg,0,true);
        string dest=Path.Combine(cache,pkg.Sha);
        if(File.Exists(dest)) {
            if(Host.IsLink(dest)) throw new IOException("Unexpected cache link.");
            if(new FileInfo(dest).Length==pkg.Size && Host.Digest(dest)==pkg.Sha) return dest;
            File.Delete(dest);
        }
        string temp=dest+".part";
        for(int i=0;i<5;i++) {
            if (Cancel) throw new OperationCanceledException();
            try {
                if(File.Exists(temp) && Host.IsLink(temp)) throw new IOException("Unexpected cache link.");
                using(var f=new FileStream(temp,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None)) {
                    if(f.Length>pkg.Size || Offline) f.SetLength(0);
                    if(Offline) {
                        using(var source=File.OpenRead(Host.Own)) {
                            source.Position=pkg.Offset;
                            Read(source,pkg,f);
                        }
                    } else if (f.Length<pkg.Size) Fetch(pkg,f);
                    f.Position=0;
                    if(f.Length!=pkg.Size || Host.Digest(f)!=pkg.Sha) {
                        f.SetLength(0);
                        throw new IOException("SHA-256 mismatch: "+pkg.Name);
                    }
                }
                File.Move(temp,dest);
                return dest;
            } catch(OperationCanceledException) { throw; }
            catch(Exception e) {
                if(Offline || i>=4 || !(e is IOException || e is WebException))
                    throw new IOException(pkg.Name+" — "+e.Message,e);
                report((int)(done*68/total),pkg.Name,"Retry "+(i+1)+" / 4");
                Thread.Sleep(1250*(i+1));
            }
        }
        throw new IOException(pkg.Name);
    }
    static bool NeedVC() {
        foreach(string name in new[]{"msvcp140.dll","msvcp140_1.dll","vcruntime140_1.dll","concrt140.dll"}) {
            string path=Path.Combine(Environment.SystemDirectory,name);
            if(!File.Exists(path) || FileVersionInfo.GetVersionInfo(path).FileMinorPart<40) return true;
        }
        return false;
    }
    static void InstallVC(string file) {
        // Microsoft supplies its own confirmation, license terms and elevation prompt.
        string tmp=Path.Combine(Work,"vc-"+Guid.NewGuid().ToString("N")+".exe");
        File.Copy(file,tmp,false);
        try {
            if(Host.Digest(tmp)!=Path.GetFileName(file)) throw new InvalidDataException("VC++ verification");
            using(var p=Process.Start(new ProcessStartInfo(tmp,"/install /norestart") {UseShellExecute=true,WorkingDirectory=Work})) {
                p.WaitForExit();
                if(p.ExitCode==3010) throw new IOException("Restart Windows and run ZIMAM Setup again.");
                if(NeedVC()) throw new IOException("Install the Microsoft Visual C++ x64 runtime to continue.");
            }
        } finally { if(File.Exists(tmp)) File.Delete(tmp); }
    }
    void Line(string line) {
        if(String.IsNullOrEmpty(line)) return;
        lock (items) File.AppendAllText(Log,line+Environment.NewLine);
        if(line.StartsWith("PACK ")) {
            var fields=line.Split(' ');
            report(70+Int32.Parse(fields[1])*17/items.Length,fields[2],"EXTRACT");
        } else if(line=="MODELS") report(88,"Athar  /  Sadeem  /  Yamm","SHA-256");
        else if(line=="TEST") report(92,"Athar  /  Sadeem  /  Yamm","CPU  ·  TEST");
    }
    static void PruneStage(string path) {
        if (Host.IsLink(path)) return;
        foreach (var file in Directory.EnumerateFiles(path)) if(!Host.IsLink(file)) File.Delete(file);
        foreach (var dir in Directory.EnumerateDirectories(path)) PruneStage(dir);
        if(!Directory.EnumerateFileSystemEntries(path).Any()) Directory.Delete(path);
    }
    public void Run(bool desktop,bool interactive,bool test) {
        ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
        Host.PlainDir(Work);
        Host.PlainDir(cache);
        File.WriteAllText(Log,"ZIMAM Setup 2.2.1  "+DateTime.UtcNow.ToString("u")+Environment.NewLine);
        string target=test ? Path.Combine(Work,"test-"+Guid.NewGuid().ToString("N")) : Host.Root;
        string parent=Path.GetDirectoryName(target);
        Host.PlainDir(parent);
        if(Directory.Exists(target)) throw new IOException("ZIMAM 2.2.1 is already installed. Use Windows Settings to remove it before reinstalling.");
        if(new DriveInfo(Path.GetPathRoot(parent)).AvailableFreeSpace<4000000000L) throw new IOException("4 GB free space required.");
        var needed=items.Where(p=>p.Kind!="vcredist" || NeedVC()).ToArray();
        total=needed.Sum(x=>x.Size);
        foreach (var pkg in needed) {
            string file=Acquire(pkg);
            done+=pkg.Size;
            if(pkg.Kind=="vcredist") {
                if (!interactive) throw new IOException("Run interactive setup to install Microsoft Visual C++.");
                InstallVC(file);
            }
        }
        if(Cancel) throw new OperationCanceledException();
        string stage=Path.Combine(parent,".stage-"+Guid.NewGuid().ToString("N"));
        if(Directory.Exists(stage)) throw new IOException("Stage is occupied.");
        Host.PlainDir(stage);
        try {
            report(69,"ZIMAM Desktop","EXTRACT");
            string rt=Path.Combine(stage,"rt");
            Directory.CreateDirectory(rt);
            var runtime=items.Single(x=>x.Kind=="runtime");
            using(var f=File.OpenRead(Path.Combine(cache,runtime.Sha))) {
                if(Host.Digest(f)!=runtime.Sha) throw new InvalidDataException("Runtime verification failed.");
                f.Position=0;
                using(var z=new ZipArchive(f,ZipArchiveMode.Read)) {
                    foreach (var e in z.Entries) {
                        if (Path.GetFileName(e.FullName)!=e.FullName || e.FullName.Contains(":")) throw new InvalidDataException();
                        e.ExtractToFile(Path.Combine(rt,e.FullName));
                    }
                }
            }
            foreach(string n in new[]{"stage.py","desktop.py","ZIMAM.exe","packages.tsv"}) WriteResource(stage,n);
            var psi=Host.Python(stage,false,"stage.py "+Host.Quote(cache));
            psi.RedirectStandardOutput=psi.RedirectStandardError=true;
            psi.StandardOutputEncoding=psi.StandardErrorEncoding=Encoding.UTF8;
            using(var p=new Process {StartInfo=psi}) {
                p.OutputDataReceived+=(s,e)=>Line(e.Data);
                p.ErrorDataReceived+=(s,e)=>Line(e.Data);
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                p.WaitForExit();
                if(p.ExitCode!=0) throw new IOException("Setup stopped during verification. See setup.log.");
            }
            report(96,"ZIMAM Desktop","VERIFY");
            var list=Directory.EnumerateFiles(stage,"*",SearchOption.AllDirectories)
                .Where(f=>!f.StartsWith(Path.Combine(stage,"user")+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)).ToArray();
            File.WriteAllLines(Path.Combine(stage,"receipt.txt"),list.Select(f=>Host.Digest(f)+"  "+f.Substring(stage.Length+1)));
            if(!String.Equals(Path.GetDirectoryName(Path.GetFullPath(stage)),parent,StringComparison.OrdinalIgnoreCase)
                || Host.IsLink(stage) || Host.IsLink(parent)) throw new IOException("Invalid stage.");
            Directory.Move(stage,target);
            try { if(!test) Host.Register(desktop); }
            catch {
                if(!test) {
                    foreach(string path in Host.Links) try {Host.Link(path,true);} catch {}
                    RegistryCleanup();
                }
                Directory.Move(target,stage);
                throw;
            }
            Line("Installed: "+target);
            if(!test) foreach(var item in needed) {
                try { File.Delete(Path.Combine(cache,item.Sha)); } catch(IOException) {} catch(UnauthorizedAccessException) {}
            }
            report(100,"ZIMAM Desktop","READY");
        } finally {
            if(Directory.Exists(stage) && Path.GetDirectoryName(stage)==parent && !Host.IsLink(parent))
                try { PruneStage(stage); } catch(IOException) {}
        }
    }
    static void RegistryCleanup() {
        using(var k=Microsoft.Win32.Registry.CurrentUser.OpenSubKey(Host.Key))
            if(k!=null && (string)k.GetValue("InstallLocation")==Host.Root)
                Microsoft.Win32.Registry.CurrentUser.DeleteSubKey(Host.Key,false);
    }
}
