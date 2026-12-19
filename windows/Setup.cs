using System;
using System.IO;
using System.Globalization;
using System.Threading;
using System.Drawing;
using System.Diagnostics;
using System.Windows.Forms;
using System.Reflection;
using System.Linq;

sealed class Setup : Form {
    static readonly Color Ink=Color.FromArgb(15,22,19), Green=Color.FromArgb(190,238,131),
        Pale=Color.FromArgb(239,244,234), Muted=Color.FromArgb(171,187,172), Line=Color.FromArgb(55,74,59);
    bool arabic=CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="ar";
    bool busy=false,finished=false;
    Engine engine;
    Label headline,body,detail,amount,phase,footer;
    Panel bar,fill;
    Button primary,language;
    CheckBox shortcut;
    string T(string en,string ar) { return arabic ? ar : en; }
    Label TextAt(int x,int y,int w,int h,string value,float size,Color color,bool bold=false) {
        var label=new Label { Text=value, ForeColor=color, Font=new Font("Segoe UI",size,bold ? FontStyle.Bold : FontStyle.Regular),
                TextAlign=ContentAlignment.MiddleLeft, AutoEllipsis=true };
        label.SetBounds(x,y,w,h);
        Controls.Add(label); return label;
    }
    Button ActionAt(int x,int y,int w,int h,Color bg,Color fg) {
        var b=new Button { FlatStyle=FlatStyle.Flat, BackColor=bg, ForeColor=fg, Font=new Font("Segoe UI",10.5f,FontStyle.Bold),Cursor=Cursors.Hand };
        b.FlatAppearance.BorderSize=0; b.SetBounds(x,y,w,h); Controls.Add(b); return b;
    }
    public Setup() {
        Text="ZIMAM Desktop   /   2.2.1";
        Font=new Font("Segoe UI",10); BackColor=Ink; ForeColor=Pale; FormBorderStyle=FormBorderStyle.FixedSingle;
        StartPosition=FormStartPosition.CenterScreen; MaximizeBox=false;
        AutoScaleDimensions=new SizeF(96,96); AutoScaleMode=AutoScaleMode.Dpi;
        ClientSize=new Size(650,456);
        Icon=Icon.ExtractAssociatedIcon(Host.Own);
        var pic=new PictureBox {Image=new Icon(Icon,48,48).ToBitmap(), SizeMode=PictureBoxSizeMode.Zoom};
        pic.SetBounds(29,23,49,49); Controls.Add(pic);
        TextAt(88,19,260,32,"ZIMAM",19,Green,true);
        TextAt(89,52,385,20,"DESKTOP     /     2.2.1     /     WINDOWS   x64",9,Muted,true);
        language=ActionAt(513,30,102,34,Line,Pale);
        var divider=new Panel {BackColor=Line}; divider.SetBounds(35,91,580,1); Controls.Add(divider);
        headline=TextAt(31,107,587,50,"",20,Pale,true);
        body=TextAt(34,158,580,87,"",11,Muted);
        detail=TextAt(34,251,360,27,"",10,Green,true);
        amount=TextAt(394,251,220,27,"",10,Pale);
        amount.TextAlign=ContentAlignment.MiddleRight;
        bar=new Panel {BackColor=Line}; bar.SetBounds(35,289,580,6); Controls.Add(bar);
        fill=new Panel {BackColor=Green}; fill.SetBounds(0,0,0,6); bar.Controls.Add(fill);
        shortcut=new CheckBox {Checked=true,ForeColor=Pale,FlatStyle=FlatStyle.Flat};
        shortcut.SetBounds(35,309,580,38); Controls.Add(shortcut);
        phase=TextAt(34,308,580,43,"",10,Muted);
        footer=TextAt(34,379,365,45,"",9,Muted);
        primary=ActionAt(420,377,195,46,Green,Ink);
        primary.Click+=(s,e)=>ClickPrimary();
        language.Click+=(s,e)=>{arabic=!arabic;Localize();};
        FormClosing+=(s,e)=>{if(busy){e.Cancel=true;if(primary.Enabled) ClickPrimary();}};
        engine=new Engine(UpdateStatus);
        Localize();
    }
    void Localize() {
        language.Text=T("العربية","English");
        foreach(Label l in new[]{headline,body,phase,footer}) l.RightToLeft=arabic ? RightToLeft.Yes : RightToLeft.No;
        shortcut.RightToLeft=arabic ? RightToLeft.Yes : RightToLeft.No;
        shortcut.Text=T("Add a desktop shortcut","إضافة اختصار على سطح المكتب");
        footer.Text="© 2026  Sohel Yousef     /     ZIMAM";
        headline.Text=T("Install ZIMAM Desktop","تثبيت زمام على هذا الجهاز");
        body.Text=engine.Offline ?
            T("Install all three models from this file. No internet or separate Python setup is needed. A Microsoft runtime prompt may appear on some PCs.",
              "سيتم تثبيت العقول الثلاثة من هذا الملف دون إنترنت أو تثبيت بايثون يدوياً. قد يطلب ويندوز موافقتك لتثبيت مكوّن من مايكروسوفت.") :
            T("Setup downloads ZIMAM, its models and a private runtime from their publishers. Allow 4 GB of free space. A Microsoft runtime prompt may appear on some PCs.",
              "سينزّل المثبّت زمام والنماذج وبيئة التشغيل الخاصة من مصادرها. وفّر ٤ غيغابايت فارغة. قد يطلب ويندوز موافقتك على تثبيت مكوّن من مايكروسوفت.");
        detail.Text="ATHAR A02    /    SADEEM S13    /    YAMM Y11";
        amount.Text=engine.Offline ? "OFFLINE    ·    CPU" : "562 MB    ·    CPU";
        primary.Text=T("Install","تثبيت");
        phase.Visible=false;
    }
    void UpdateStatus(int percent,string name,string text) {
        if(InvokeRequired) { BeginInvoke(new Action<int,string,string>(UpdateStatus),percent,name,text); return; }
        detail.Text=name; amount.Text=text;
        fill.Width=(bar.Width*percent)/100;
        fill.Height=bar.Height;
        phase.Text=percent<69?T("Verifying downloads · You can resume if interrupted.","نتحقق من الملفات ويمكن استئناف التنزيل عند انقطاعه.") :
            percent<88?T("Installing components…","جارٍ تثبيت المكونات…") :
            percent<92?T("Checking model files…","جارٍ التحقق من ملفات النماذج…"):
            T("Testing all three models on the CPU. This may take a few minutes.","اختبار العقول الثلاثة على المعالج. قد يستغرق هذا بضع دقائق.");
        if(percent>=69) primary.Enabled=false;
    }
    void ClickPrimary() {
        if(finished) { Process.Start(Host.Installed); Close(); return; }
        if(busy) {
            engine.Cancel=true; primary.Enabled=false;
            phase.Text=T("Stopping…","جارٍ الإيقاف…"); return;
        }
        language.Visible=false;
        bool desktop=shortcut.Checked;
        busy=true;
        primary.Text=T("Pause setup","إيقاف مؤقت");
        shortcut.Visible=false; phase.Visible=true;
        headline.Text=T("Setting up your desktop","جارٍ تجهيز زمام");
        body.Text=T("ZIMAM uses a private environment in your Windows account. Existing projects and Python installations are kept separate.",
                    "يستخدم زمام بيئة خاصة ضمن حساب ويندوز. تبقى مشاريعك السابقة ونسخ بايثون الأخرى منفصلة.");
        engine=new Engine(UpdateStatus);
        var thread=new Thread(delegate() {
            Exception failure=null;
            try {engine.Run(desktop,true,false);}
            catch(Exception e) {failure=e; LogFailure(e);}
            BeginInvoke(new Action(()=>Complete(failure)));
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
    }
    void Complete(Exception failure) {
        busy=false; primary.Enabled=true;
        if(failure==null) {
            finished=true; primary.Text=T("Open ZIMAM","فتح زمام");
            headline.Text=T("Ready to open","زمام جاهز للتشغيل");
            body.Text=T("Athar, Sadeem and Yamm passed the local startup tests. Open your own video to begin. Always review detections yourself.",
                        "اجتازت عقول أثر وسديم ويم فحص التشغيل المحلي. اختر فيديو من جهازك للبدء وراجع النتائج بنفسك.");
            phase.Text=Host.Root; return;
        }
        bool paused=engine.Cancel || failure is OperationCanceledException;
        primary.Text=T("Resume","متابعة");
        headline.Text=paused?T("Installation paused","تم إيقاف التثبيت مؤقتاً"):T("Setup could not finish","تعذّر إكمال التثبيت");
        body.Text=paused?T("Verified files are saved. Resume now or reopen this installer later.","تم حفظ الملفات المتحقق منها. يمكنك المتابعة الآن أو فتح المثبت لاحقاً."):failure.Message;
        phase.Text=Engine.Log;
    }
    static void LogFailure(Exception e) {
        try {File.AppendAllText(Engine.Log,e.GetType().Name+" "+e.Message+Environment.NewLine);} catch {}
    }
    [STAThread] static int Main(string[] args) {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool cli=args.Length>0;
        try {
            bool first;
            using(var gate=new Mutex(true,@"Local\ZIMAMSetup221",out first)) {
                if(!first) throw new IOException("ZIMAM Setup is already running.");
                if(cli) {
                    if(args.Length==1 && args[0]=="--install") new Engine((a,b,c)=>{}).Run(true,false,false);
                    else if(args.Length==1 && args[0]=="--test") new Engine((a,b,c)=>{}).Run(false,false,true);
                    else return 2;
                } else if(File.Exists(Host.Installed)) {
                    if(MessageBox.Show("ZIMAM Desktop 2.2.1 is installed. Open it now?\nزمام مثبت بالفعل. هل تريد فتحه؟",Host.AppName,MessageBoxButtons.YesNo)==DialogResult.Yes) Process.Start(Host.Installed);
                } else Application.Run(new Setup());
            }
            return 0;
        } catch(Exception e) {
            LogFailure(e);
            if(!cli) MessageBox.Show(e.Message,Host.AppName,MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
