import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import os
from ultralytics import YOLO

# --- PHẦN 1: LOAD MODEL ---
model_path = os.path.join('model', 'last.pt')
model = None

try:
    print(f"Đang tải model từ: {model_path}")
    if not os.path.exists(model_path):
        # Nếu không có file model, bỏ comment dòng dưới để dùng model mặc định test
        # model_path = 'yolov8n.pt' 
        raise FileNotFoundError(f"Không tìm thấy file tại: {os.path.abspath(model_path)}")
        
    model = YOLO(model_path)
    print("✅ Đã load model thành công!")
except Exception as e:
    print("❌ LỖI LOAD MODEL:")
    print(e)
    input("Nhấn Enter để thoát...")
    exit()

# --- PHẦN 2: GIAO DIỆN ---
class App:
    def __init__(self, window):
        self.window = window
        self.window.title("Nhận Diện Đồ Chơi YOLOv8")
        self.window.geometry("950x750")
        
        self.current_image_path = None
        self.cap = None      
        self.is_cam_on = False 

        # Tiêu đề
        tk.Label(window, text="PHẦN MỀM NHẬN DIỆN ĐỒ CHƠI", font=("Arial", 18, "bold"), fg="#333").pack(pady=15)

        # Khung hiển thị ảnh/webcam
        self.lbl_image = tk.Label(window, text="Chưa chọn ảnh", bg="#eee", width=80, height=25)
        self.lbl_image.pack(pady=10)

        # Khung nút bấm
        btn_frame = tk.Frame(window)
        btn_frame.pack(pady=20)

        # Nút Chọn Ảnh
        tk.Button(btn_frame, text="📂 Chọn Ảnh", command=self.select_image, width=15, height=2, 
                  bg="#2196F3", fg="white", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)
        
        # Nút Nhận Diện (cho ảnh tĩnh)
        tk.Button(btn_frame, text="🔍 Nhận Diện Ảnh", command=self.detect_image, width=15, height=2, 
                  bg="#FF5722", fg="white", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)

        # Nút Webcam
        self.btn_webcam = tk.Button(btn_frame, text="📷 Bật Webcam", command=self.toggle_camera, width=15, height=2, 
                                    bg="#4CAF50", fg="white", font=("Arial", 10, "bold"))
        self.btn_webcam.pack(side=tk.LEFT, padx=10)

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

    # --- CÁC HÀM XỬ LÝ ẢNH TĨNH ---
    def select_image(self):
        if self.is_cam_on:
            self.toggle_camera() 

        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if path:
            self.current_image_path = path
            self.show_image(path)

    def show_image(self, path):
        img = Image.open(path)
        img.thumbnail((700, 450)) 
        self.img_tk = ImageTk.PhotoImage(img)
        self.lbl_image.config(image=self.img_tk, width=0, height=0, text="")

    def detect_image(self):
        if self.is_cam_on:
            messagebox.showwarning("Chú ý", "Vui lòng tắt Webcam trước khi nhận diện ảnh tĩnh.")
            return

        if not self.current_image_path:
            messagebox.showwarning("Chú ý", "Bạn chưa chọn ảnh nào!")
            return

        results = model(self.current_image_path)
        res_plotted = results[0].plot()
        res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
        
        img_pil = Image.fromarray(res_rgb)
        img_pil.thumbnail((700, 450))
        self.img_tk_res = ImageTk.PhotoImage(img_pil)
        self.lbl_image.config(image=self.img_tk_res)
        
        messagebox.showinfo("Hoàn tất", f"Tìm thấy {len(results[0].boxes)} đối tượng!")

    # --- CÁC HÀM XỬ LÝ WEBCAM ---
    def toggle_camera(self):
        if self.is_cam_on:
            # Tắt cam
            self.is_cam_on = False
            if self.cap:
                self.cap.release()
            self.lbl_image.config(image="", text="Đã tắt Webcam", bg="#eee")
            self.btn_webcam.config(text="📷 Bật Webcam", bg="#4CAF50")
        else:
            # Bật cam
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Lỗi", "Không thể mở Webcam!")
                return
            
            self.is_cam_on = True
            self.btn_webcam.config(text="🛑 Tắt Webcam", bg="#d32f2f")
            self.update_webcam()

    def update_webcam(self):
        if self.is_cam_on and self.cap:
            ret, frame = self.cap.read()
            if ret:
                # === SỬA LỖI NGƯỢC WEBCAM TẠI ĐÂY ===
                # 1: Lật ngang (trái phải), 0: Lật dọc (trên dưới), -1: Lật cả hai
                frame = cv2.flip(frame, 1) 
                # =====================================

                # 1. Nhận diện
                results = model(frame, verbose=False)
                
                # 2. Vẽ khung nhận diện
                res_plotted = results[0].plot()

                # 3. Chuyển hệ màu
                img_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)

                # 4. Resize hiển thị
                img_pil.thumbnail((700, 450))
                imgtk = ImageTk.PhotoImage(image=img_pil)

                self.lbl_image.imgtk = imgtk
                self.lbl_image.config(image=imgtk, width=0, height=0, text="")

            self.window.after(10, self.update_webcam)

    def on_closing(self):
        if self.cap:
            self.cap.release()
        self.window.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()