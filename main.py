import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import distance

# --- Thuật toán xử lý LIME ---

def get_sparse_neighbor(p, n, m):
    i, j = p // m, p % m
    d = {}
    if i - 1 >= 0: d[(i - 1) * m + j] = (i - 1, j, 0)
    if i + 1 < n: d[(i + 1) * m + j] = (i + 1, j, 0)
    if j - 1 >= 0: d[i * m + j - 1] = (i, j - 1, 1)
    if j + 1 < m: d[i * m + j + 1] = (i, j + 1, 1)
    return d

def refine_illumination_map(L, gamma, lambda_, sigma=3):
    size = 15
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            kernel[i, j] = np.exp(-0.5 * (distance.euclidean((i, j), (size // 2, size // 2)) ** 2) / (sigma ** 2))
    
    eps = 1e-3
    wx = 1 / (np.abs(cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=1)) + eps)
    wy = 1 / (np.abs(cv2.Sobel(L, cv2.CV_64F, 0, 1, ksize=1)) + eps)
    
    n, m = L.shape
    L_1d = L.flatten()
    row, col, data = [], [], []
    
    for p in range(n * m):
        diag = 0
        for q, (k, l, x) in get_sparse_neighbor(p, n, m).items():
            weight = wx[k, l] if x else wy[k, l]
            row.append(p); col.append(q); data.append(-weight)
            diag += weight
        row.append(p); col.append(p); data.append(diag)
        
    F = csr_matrix((data, (row, col)), shape=(n * m, n * m))
    A = diags([np.ones(n * m)], [0]) + lambda_ * F
    L_refined = spsolve(A, L_1d).reshape((n, m))
    
    return np.clip(L_refined, eps, 1) ** gamma

def lime_enhance_process(image_bgr, gamma_val, lambda_val):
    im = image_bgr.astype(float) / 255.
    L = np.max(im, axis=-1)
    L_refined = refine_illumination_map(L, gamma_val, lambda_val)
    L_3d = np.repeat(L_refined[..., None], 3, axis=-1)
    enhanced = im / L_3d
    return np.clip(enhanced * 255, 0, 255).astype("uint8")

# --- Giao diện ứng dụng ---

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("LIME Image Enhancement - Before vs After")
        self.geometry("1400x800")
        ctk.set_appearance_mode("dark")

        self.input_image = None
        self.processed_image = None

        # Cấu trúc lưới chính
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- Sidebar ---
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.label_title = ctk.CTkLabel(self.sidebar, text="ĐIỀU CHỈNH", font=ctk.CTkFont(size=20, weight="bold"))
        self.label_title.pack(pady=20)

        self.btn_open = ctk.CTkButton(self.sidebar, text="Chọn ảnh đầu vào", command=self.load_image)
        self.btn_open.pack(pady=10, padx=20)

        self.gamma_label = ctk.CTkLabel(self.sidebar, text="Gamma (Độ sáng): 0.60")
        self.gamma_label.pack(pady=(20, 0))
        self.gamma_slider = ctk.CTkSlider(self.sidebar, from_=0.1, to=1.5, command=self.update_labels)
        self.gamma_slider.set(0.6)
        self.gamma_slider.pack(pady=10, padx=20)

        self.lambda_label = ctk.CTkLabel(self.sidebar, text="Lambda (Làm mịn): 0.15")
        self.lambda_label.pack(pady=(10, 0))
        self.lambda_slider = ctk.CTkSlider(self.sidebar, from_=0.01, to=1.0, command=self.update_labels)
        self.lambda_slider.set(0.15)
        self.lambda_slider.pack(pady=10, padx=20)

        self.btn_run = ctk.CTkButton(self.sidebar, text="BẮT ĐẦU XỬ LÝ", fg_color="#2ecc71", hover_color="#27ae60", command=self.process)
        self.btn_run.pack(pady=40, padx=20)

        # --- Vùng hiển thị ảnh (So sánh) ---
        self.display_frame = ctk.CTkFrame(self)
        self.display_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        
        # Chia display_frame thành 2 cột cho Trước và Sau
        self.display_frame.grid_columnconfigure((0, 1), weight=1)
        self.display_frame.grid_rowconfigure(1, weight=1)

        # Tiêu đề ảnh
        self.label_before = ctk.CTkLabel(self.display_frame, text="ẢNH GỐC", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_before.grid(row=0, column=0, pady=(10, 0))
        
        self.label_after = ctk.CTkLabel(self.display_frame, text="ẢNH ĐÃ XỬ LÝ", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_after.grid(row=0, column=1, pady=(10, 0))

        # Nhãn chứa ảnh
        self.img_before_label = ctk.CTkLabel(self.display_frame, text="Chưa có ảnh")
        self.img_before_label.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        
        self.img_after_label = ctk.CTkLabel(self.display_frame, text="Chưa có kết quả")
        self.img_after_label.grid(row=1, column=1, padx=10, pady=10, sticky="nsew")

    def update_labels(self, _):
        self.gamma_label.configure(text=f"Gamma (Độ sáng): {self.gamma_slider.get():.2f}")
        self.lambda_label.configure(text=f"Lambda (Làm mịn): {self.lambda_slider.get():.2f}")

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp")])
        if path:
            self.input_image = cv2.imread(path)
            self.processed_image = None # Xóa kết quả cũ
            self.img_after_label.configure(image=None, text="Chưa có kết quả")
            self.update_display_images()

    def update_display_images(self, result_bgr=None):
        if self.input_image is None:
            return

        # Tính toán kích thước phù hợp (mỗi ảnh chiếm tối đa một nửa chiều rộng màn hình)
        available_width = (self.winfo_width() - 400) // 2 
        available_height = self.winfo_height() - 200

        def get_ctk_image(img_bgr):
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            
            ratio = min(available_width/img_pil.width, available_height/img_pil.height)
            new_size = (int(img_pil.width * ratio), int(img_pil.height * ratio))
            img_pil = img_pil.resize(new_size, Image.Resampling.LANCZOS)
            
            return ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=new_size)

        # Hiển thị ảnh gốc
        self.img_before_label.configure(image=get_ctk_image(self.input_image), text="")

        # Hiển thị ảnh kết quả nếu có
        if result_bgr is not None:
            self.img_after_label.configure(image=get_ctk_image(result_bgr), text="")

    def process(self):
        if self.input_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return

        self.btn_run.configure(text="ĐANG XỬ LÝ...", state="disabled")
        self.update()

        try:
            g = self.gamma_slider.get()
            l = self.lambda_slider.get()
            
            # Xử lý bằng thuật toán LIME
            result = lime_enhance_process(self.input_image, g, l)
            self.processed_image = result
            
            # Cập nhật hiển thị cả hai ảnh
            self.update_display_images(result_bgr=result)
            
            messagebox.showinfo("Thành công", "Đã xử lý xong!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra: {str(e)}")
        finally:
            self.btn_run.configure(text="BẮT ĐẦU XỬ LÝ", state="normal")

if __name__ == "__main__":
    app = App()
    app.mainloop()