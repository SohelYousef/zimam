import customtkinter as ctk
import tkinter
import tkintermapview
from tkinter import filedialog, messagebox
from pymavlink import mavutil
from PIL import Image, ImageTk
import cv2
import threading
import time
import json
import os
import winsound
import math
from ultralytics import YOLO

# --- إعدادات المظهر العام ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# اسم ملف الإعدادات
CONFIG_FILE = "zimam_fleet_config.json"

# ==============================================================================
# 1. كلاس إدارة الدرون (MAVLink & RTSP Handler)
# ==============================================================================
class RealDroneHandler:
    def __init__(self, id, config):
        self.id = id
        self.name = config.get("name", f"Unit-{id:02d}")
        self.connection_string = config.get("connection", "udp:127.0.0.1:14550")
        self.rtsp_url = config.get("rtsp", "") 
        self.baud = config.get("baud", 57600)
        
        self.connected = False
        self.vehicle = None
        self.lat = 0.0
        self.lon = 0.0
        self.battery = 0
        self.is_alerting = False
        self.alert_msg = ""

    def connect(self):
        if self.connected: return
        def _thread():
            try:
                self.vehicle = mavutil.mavlink_connection(self.connection_string, baud=self.baud)
                self.vehicle.wait_heartbeat(timeout=5)
                self.connected = True
                threading.Thread(target=self.telemetry_loop, daemon=True).start()
            except: 
                self.connected = False
        threading.Thread(target=_thread, daemon=True).start()

    def telemetry_loop(self):
        while self.connected:
            try:
                msg = self.vehicle.recv_match(blocking=True, timeout=1)
                if not msg: continue
                
                type = msg.get_type()
                if type == 'GLOBAL_POSITION_INT':
                    self.lat = msg.lat / 1e7
                    self.lon = msg.lon / 1e7
                if type == 'SYS_STATUS':
                    self.battery = msg.battery_remaining
                if type == 'STATUSTEXT':
                    text = msg.text.upper()
                    if "FIRE" in text or "WEAPON" in text or "DROWN" in text: 
                        self.trigger_alert(text)
            except:
                self.connected = False
                break

    def trigger_alert(self, text):
        self.is_alerting = True
        self.alert_msg = text

    def clear_alert(self):
        self.is_alerting = False
    
    def disconnect(self):
        if self.vehicle: self.vehicle.close()
        self.connected = False


# ==============================================================================
# 2. الواجهة الرئيسية (ZIMAM G11 - PORTABLE COMMANDER)
# ==============================================================================
class ZimamUltimate(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("ZIMAM G11 - PORTABLE COMMANDER")
        self.geometry("1800x1000")
        
        self.fleet = []
        self.current_system = "SADEEM"
        self.cap = None
        self.is_video_running = False
        self.active_model = None
        self.watched_drone = None 
        self.emergency_mode = False 

        # --- الحركة الذكية (PORTABLE PATHS) ---
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.models_dir = os.path.join(self.base_dir, "models")

        self.load_fleet_config()
        self.load_ai_models()

        self.grid_columnconfigure(1, weight=1) 
        self.grid_rowconfigure(0, weight=1)

        self.setup_left_sidebar()
        self.setup_center_operations()
        self.setup_right_fleet()

        self.update_gui_loop()
        self.change_system_theme("SADEEM")

    # --------------------------------------------------------------------------
    # تحميل العقول (ديناميكي من مجلد models)
    # --------------------------------------------------------------------------
    def load_ai_models(self):
        print("\n" + "="*40)
        print("🧠 INITIALIZING PORTABLE BRAIN SYSTEM...")
        print(f"📂 Reading models from: {self.models_dir}")
        self.models = {}
        
        def load_model(system_name, filenames):
            if isinstance(filenames, str): filenames = [filenames]
            
            for fname in filenames:
                path = os.path.join(self.models_dir, fname)
                if os.path.exists(path):
                    try:
                        model = YOLO(path)
                        print(f"✅ {system_name} ONLINE (Source: {fname})")
                        return model
                    except Exception as e:
                        print(f"❌ {system_name} ERROR: {e}")
                        return None
            
            print(f"❌ {system_name} NOT FOUND in 'models' folder!")
            return None

        # 1. سديم (جربنا الاسمين لضمان العمل)
        self.models['SADEEM'] = load_model("SADEEM", ["sadeem.pt", "sadem.pt"])
        
        # 2. يَمّ
        self.models['YAMM'] = load_model("YAMM", "yamm.pt")
        
        # 3. حزم
        self.models['HAZM'] = load_model("HAZM", "hazm.pt")
        
        print("="*40 + "\n")
        self.active_model = self.models.get('SADEEM')

    def load_fleet_config(self):
        config_path = os.path.join(self.base_dir, CONFIG_FILE)
        data = {}
        # --- التصحيح هنا: فصل الأسطر ---
        if os.path.exists(config_path):
            try: 
                with open(config_path, 'r') as f: 
                    data = json.load(f)
            except: 
                pass
        
        for i in range(1, 51):
            key = str(i)
            default_conf = {"name": f"D-{i:02d}", "connection": "udp:127.0.0.1:14550", "rtsp": ""}
            conf = data.get(key, default_conf)
            self.fleet.append(RealDroneHandler(i, conf))

    def save_fleet_config(self):
        config_path = os.path.join(self.base_dir, CONFIG_FILE)
        data = {}
        for drone in self.fleet:
            data[str(drone.id)] = {
                "name": drone.name,
                "connection": drone.connection_string,
                "rtsp": drone.rtsp_url,
                "baud": drone.baud
            }
        with open(config_path, 'w') as f: 
            json.dump(data, f)

    # --------------------------------------------------------------------------
    # الواجهة
    # --------------------------------------------------------------------------
    def setup_left_sidebar(self):
        self.sidebar_l = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar_l.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(self.sidebar_l, text="🦅 ZIMAM\nSYSTEM", font=("Impact", 28)).pack(pady=30)
        
        self.lbl_global_status = ctk.CTkLabel(self.sidebar_l, text="STATUS: SECURE", font=("Arial", 16, "bold"), text_color="green")
        self.lbl_global_status.pack(pady=5)
        
        self.btn_ack_alarm = ctk.CTkButton(self.sidebar_l, text="🔕 SILENCE ALARM", fg_color="gray", state="disabled", command=self.clear_all_alarms)
        self.btn_ack_alarm.pack(fill="x", padx=20, pady=5)

        ctk.CTkFrame(self.sidebar_l, height=2, fg_color="gray").pack(fill="x", pady=15)

        self.btn_sadeem = ctk.CTkButton(self.sidebar_l, text="🔥 SADEEM (FIRE)", height=40, command=lambda: self.switch_system("SADEEM"))
        self.btn_sadeem.pack(fill="x", padx=10, pady=5)
        self.btn_yamm = ctk.CTkButton(self.sidebar_l, text="🌊 YAMM (RESCUE)", height=40, command=lambda: self.switch_system("YAMM"))
        self.btn_yamm.pack(fill="x", padx=10, pady=5)
        self.btn_hazm = ctk.CTkButton(self.sidebar_l, text="👮 HAZM (SECURITY)", height=40, command=lambda: self.switch_system("HAZM"))
        self.btn_hazm.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(self.sidebar_l, text="SOURCE:", font=("Arial", 12, "bold")).pack(anchor="w", padx=20, pady=(20,5))
        self.source_menu = ctk.CTkOptionMenu(self.sidebar_l, values=["📂 Video File", "📷 Webcam", "📡 Fleet Link"], command=self.on_source_change)
        self.source_menu.pack(pady=5)
        
        self.entry_src = ctk.CTkEntry(self.sidebar_l, placeholder_text="Path...", width=160)
        self.entry_src.pack(pady=5)
        self.btn_browse = ctk.CTkButton(self.sidebar_l, text="📂", width=30, command=self.browse_file)
        self.btn_browse.pack(pady=2)
        
        self.btn_cam_start = ctk.CTkButton(self.sidebar_l, text="▶ START", fg_color="green", command=self.start_video)
        self.btn_cam_start.pack(pady=10)
        self.btn_cam_stop = ctk.CTkButton(self.sidebar_l, text="⏹ STOP", fg_color="#c0392b", state="disabled", command=self.stop_video)
        self.btn_cam_stop.pack(pady=5)
        
        self.lbl_feed_info = ctk.CTkLabel(self.sidebar_l, text="", text_color="orange", font=("Arial", 10))
        self.lbl_feed_info.pack(pady=5)

    def on_source_change(self, choice):
        if "Video" in choice:
            self.entry_src.configure(state="normal"); self.btn_browse.configure(state="normal")
        else:
            self.entry_src.configure(state="disabled"); self.btn_browse.configure(state="disabled")

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Video", "*.mp4;*.avi;*.mkv;*.mov")])
        if filename: self.entry_src.delete(0, "end"); self.entry_src.insert(0, filename)

    def setup_center_operations(self):
        self.center_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="#101010")
        self.center_frame.grid(row=0, column=1, sticky="nsew")
        self.center_frame.grid_rowconfigure(0, weight=1)
        self.center_frame.grid_rowconfigure(1, weight=1) 
        self.center_frame.grid_columnconfigure(0, weight=1)

        self.video_frame = ctk.CTkFrame(self.center_frame, corner_radius=0, fg_color="black")
        self.video_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.lbl_video_status = ctk.CTkLabel(self.video_frame, text="ZIMAM READY", font=("Arial", 20))
        self.lbl_video_status.place(relx=0.5, rely=0.5, anchor="center")
        self.video_canvas = tkinter.Canvas(self.video_frame, bg="black", highlightthickness=0)
        self.video_canvas.pack(fill="both", expand=True)

        self.map_view = tkintermapview.TkinterMapView(self.center_frame, corner_radius=0)
        self.map_view.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.map_view.set_tile_server("https://mt0.google.com/vt/lyrs=y&hl=en&x={x}&y={y}&z={z}", max_zoom=22)
        self.map_view.set_position(25.0, 45.0); self.map_view.set_zoom(5)
        self.map_markers = [None] * 50

    def setup_right_fleet(self):
        self.sidebar_r = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar_r.grid(row=0, column=2, sticky="nsew")
        ctk.CTkLabel(self.sidebar_r, text="FLEET STATUS", font=("Arial", 14, "bold")).pack(pady=10)
        self.fleet_scroll = ctk.CTkScrollableFrame(self.sidebar_r, label_text="Units")
        self.fleet_scroll.pack(fill="both", expand=True, padx=5, pady=5)
        self.drone_ui_btns = []
        for drone in self.fleet:
            btn = ctk.CTkButton(self.fleet_scroll, text=f"{drone.name} [OFF]", anchor="w", fg_color="#333", height=30,
                                command=lambda d=drone: self.select_drone(d))
            btn.pack(fill="x", pady=2); self.drone_ui_btns.append(btn)

    # --------------------------------------------------------------------------
    # المنطق
    # --------------------------------------------------------------------------
    def switch_system(self, sys_name):
        self.current_system = sys_name
        self.change_system_theme(sys_name)
        if sys_name == "SADEEM": self.active_model = self.models.get('SADEEM')
        elif sys_name == "YAMM": self.active_model = self.models.get('YAMM')
        elif sys_name == "HAZM": self.active_model = self.models.get('HAZM')
        status = "ONLINE" if self.active_model else "OFFLINE"
        print(f"🔄 SYSTEM: {sys_name} -> {status}")

    def change_system_theme(self, sys_name):
        self.btn_sadeem.configure(fg_color="transparent")
        self.btn_yamm.configure(fg_color="transparent")
        self.btn_hazm.configure(fg_color="transparent")
        color = "gray"
        if sys_name == "SADEEM": color = "#e74c3c"; self.btn_sadeem.configure(fg_color=color)
        elif sys_name == "YAMM": color = "#3498db"; self.btn_yamm.configure(fg_color=color)
        elif sys_name == "HAZM": color = "#8e44ad"; self.btn_hazm.configure(fg_color=color)
        self.video_frame.configure(border_width=2, border_color=color)

    def start_video(self):
        choice = self.source_menu.get()
        target = None
        if "Video" in choice: target = self.entry_src.get()
        elif "Webcam" in choice: target = 0
        elif "Fleet" in choice: 
            if self.watched_drone and self.watched_drone.rtsp_url: target = self.watched_drone.rtsp_url
            else: messagebox.showwarning("Error", "No Video URL!"); return
        if not target and target != 0: return
        self.start_capture_thread(target)

    def start_capture_thread(self, target):
        self.stop_video(); time.sleep(0.2)
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened(): print("❌ Error opening source"); return
        self.is_video_running = True
        self.btn_cam_start.configure(state="disabled"); self.btn_cam_stop.configure(state="normal")
        self.lbl_video_status.place_forget()
        threading.Thread(target=self.video_processing_loop, daemon=True).start()

    def stop_video(self):
        self.is_video_running = False
        if self.cap: self.cap.release()
        self.video_canvas.delete("all")
        self.lbl_video_status.place(relx=0.5, rely=0.5, anchor="center")
        self.btn_cam_start.configure(state="normal"); self.btn_cam_stop.configure(state="disabled")

    def video_processing_loop(self):
        while self.is_video_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret: break

            if self.active_model:
                # conf=0.20 : توازن بين الحساسية والدقة
                results = self.active_model(frame, stream=True, conf=0.20, imgsz=640, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cls_name = r.names[int(box.cls[0])].lower()
                        conf = float(box.conf[0])
                        
                        color = (0, 255, 0)
                        draw = True
                        
                        # --- منطق الكشف ---
                        if self.current_system == "SADEEM":
                            if "fire" in cls_name: color = (0, 0, 255)
                            elif "smoke" in cls_name: color = (100, 100, 100)
                            else: draw = False 

                        elif self.current_system == "YAMM":
                            if "drowning" in cls_name: color = (255, 0, 0)
                            elif "person" in cls_name: color = (0, 255, 255)
                            elif "boat" in cls_name: color = (255, 165, 0)
                            else: draw = False

                        elif self.current_system == "HAZM":
                            # الكشف الأمني المتقدم
                            if "handgun" in cls_name or "pistol" in cls_name or "rifle" in cls_name: 
                                color = (0, 0, 255) # خطر
                            elif "knife" in cls_name: 
                                color = (255, 0, 255) # سكين (بنفسجي)
                            else: 
                                draw = False
                        
                        if draw:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                            cv2.putText(frame, f"{cls_name.upper()} {int(conf*100)}%", (x1, y1-10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            frame = cv2.resize(frame, (960, 540))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(image=Image.fromarray(frame))
            try: self.video_canvas.image = img; self.video_canvas.create_image(0, 0, image=img, anchor="nw")
            except: pass

    # --------------------------------------------------------------------------
    # الطوارئ
    # --------------------------------------------------------------------------
    def engage_emergency_mode(self, drone):
        if self.emergency_mode and self.watched_drone == drone: return
        self.emergency_mode = True
        self.stop_video()
        self.lbl_global_status.configure(text=f"⚠ ALERT: {drone.name}", text_color="red")
        self.btn_ack_alarm.configure(state="normal", fg_color="red")
        self.source_menu.set("📡 Fleet Link"); self.select_drone(drone, auto_open=False)
        threading.Thread(target=self.play_siren, daemon=True).start()
        if drone.rtsp_url: self.start_capture_thread(drone.rtsp_url)

    def clear_all_alarms(self):
        self.emergency_mode = False
        self.lbl_global_status.configure(text="STATUS: SECURE", text_color="green")
        self.btn_ack_alarm.configure(state="disabled", fg_color="gray")
        self.stop_video()
        for drone in self.fleet: drone.clear_alert()

    def play_siren(self):
        for _ in range(3):
            if not self.emergency_mode: break
            try: winsound.Beep(1000, 400); winsound.Beep(1500, 400)
            except: pass

    def select_drone(self, drone, auto_open=True):
        self.watched_drone = drone
        if "Fleet" in self.source_menu.get(): self.lbl_feed_info.configure(text=f"Linked: {drone.name}")
        if auto_open:
            win = ctk.CTkToplevel(self)
            win.title(f"CONFIG: {drone.name}"); win.geometry("350x450")
            ctk.CTkLabel(win, text="MAVLink Connection").pack()
            e1 = ctk.CTkEntry(win, width=300); e1.pack(); e1.insert(0, drone.connection_string)
            ctk.CTkLabel(win, text="RTSP Video URL").pack()
            e2 = ctk.CTkEntry(win, width=300); e2.pack(); e2.insert(0, drone.rtsp_url)
            def save():
                drone.connection_string = e1.get(); drone.rtsp_url = e2.get(); self.save_fleet_config(); win.destroy()
            ctk.CTkButton(win, text="SAVE", command=save).pack(pady=10)
            
            ctk.CTkFrame(win, height=2, fg_color="gray").pack(fill="x", pady=10)
            ctk.CTkLabel(win, text="⚠ SIMULATION ⚠", text_color="orange").pack()
            def sim_fire(): drone.trigger_alert("FIRE DETECTED"); win.destroy()
            ctk.CTkButton(win, text="🔥 SIM FIRE", fg_color="red", command=sim_fire).pack(pady=5)
            def sim_weapon(): drone.trigger_alert("WEAPON DETECTED"); win.destroy()
            ctk.CTkButton(win, text="🔫 SIM WEAPON", fg_color="purple", command=sim_weapon).pack(pady=5)

    def update_gui_loop(self):
        for i, drone in enumerate(self.fleet):
            btn = self.drone_ui_btns[i]
            if drone.is_alerting:
                self.engage_emergency_mode(drone); btn.configure(fg_color="red", text=f"⚠ {drone.name}")
            else:
                status = f"{int(drone.battery)}%" if drone.connected else "OFF"
                color = "green" if drone.connected else "#333"
                if self.watched_drone == drone: btn.configure(border_width=2, border_color="cyan")
                else: btn.configure(border_width=0)
                btn.configure(text=f"{drone.name} [{status}]", fg_color=color)
                if drone.connected and drone.lat != 0:
                    if self.map_markers[i]: self.map_markers[i].set_position(drone.lat, drone.lon)
                    else: self.map_markers[i] = self.map_view.set_marker(drone.lat, drone.lon, text=drone.name)
        self.after(1000, self.update_gui_loop)

if __name__ == "__main__":
    app = ZimamUltimate()
    app.mainloop()