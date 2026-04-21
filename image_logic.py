import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from tkinter import filedialog, messagebox
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import convolve
from scipy.spatial import distance

# --- Các hàm bổ trợ từ utils.py và exposure_enhancement.py ---

def get_sparse_neighbor(p: int, n: int, m: int):
    """Xác định các lân cận để xây dựng ma trận thưa."""
    i, j = p // m, p % m
    d = {}
    if i - 1 >= 0: d[(i - 1) * m + j] = (i - 1, j, 0)
    if i + 1 < n: d[(i + 1) * m + j] = (i + 1, j, 0)
    if j - 1 >= 0: d[i * m + j - 1] = (i, j - 1, 1)
    if j + 1 < m: d[i * m + j + 1] = (i, j + 1, 1)
    return d

def create_spacial_affinity_kernel(spatial_sigma: float, size: int = 15):
    """Tạo kernel Gaussian cho trọng số không gian."""
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            dist = distance.euclidean((i, j), (size // 2, size // 2))
            kernel[i, j] = np.exp(-0.5 * (dist ** 2) / (spatial_sigma ** 2))
    return kernel

def compute_smoothness_weights(L: np.ndarray, x: int, kernel: np.ndarray, eps: float = 1e-3):
    """Tính toán trọng số làm mịn bản đồ độ sáng."""
    Lp = cv2.Sobel(L, cv2.CV_64F, int(x == 1), int(x == 0), ksize=1)
    T = convolve(np.ones_like(L), kernel, mode='constant')
    T = T / (np.abs(convolve(Lp, kernel, mode='constant')) + eps)
    return T / (np.abs(Lp) + eps)

def refine_illumination_map_linear(L: np.ndarray, gamma: float, lambda_: float, kernel: np.ndarray, eps: float = 1e-3):
    """Tinh chỉnh bản đồ độ sáng bằng hệ phương trình tuyến tính (LIME)."""
    wx = compute_smoothness_weights(L, x=1, kernel=kernel, eps=eps)
    wy = compute_smoothness_weights(L, x=0, kernel=kernel, eps=eps)

    n, m = L.shape
    L_1d = L.copy().flatten()

    row, column, data = [], [], []
    for p in range(n * m):
        diag = 0
        for q, (k, l, is_x) in get_sparse_neighbor(p, n, m).items():
            weight = wx[k, l] if is_x else wy[k, l]
            row.append(p)
            column.append(q)
            data.append(-weight)
            diag += weight
        row.append(p)
        column.append(p)
        data.append(diag)
    
    F = csr_matrix((data, (row, column)), shape=(n * m, n * m))
    Id = diags([np.ones(n * m)], [0])
    A = Id + lambda_ * F
    L_refined = spsolve(csr_matrix(A), L_1d).reshape((n, m))
    
    return np.clip(L_refined, eps, 1) ** gamma

# --- Giao diện ứng dụng ---

class LIMEApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("LIME Image Enhancer (No DUAL)")
        self.geometry("1400x800")
        ctk.set_appearance_mode("dark")

        self.input_image = None

        # Sidebar setup
        self.sidebar = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar.pack(side="left", fill="y", padx=10, pady=10)
        
        ctk.CTkLabel(self.sidebar, text="THÔNG SỐ LIME", font=("Arial", 22, "bold")).pack(pady=20)
        ctk.CTkButton(self.sidebar, text="Mở ảnh", command=self.load_image).pack(pady=10)

        # Gamma Slider
        self.gamma_label = ctk.CTkLabel(self.sidebar, text="Gamma (Độ sáng): 0.60")
        self.gamma_label.pack(pady=(20, 0))
        self.gamma_slider = ctk.CTkSlider(self.sidebar, from_=0.1, to=1.5, command=self.update_ui)
        self.gamma_slider.set(0.6)
        self.gamma_slider.pack(pady=10)

        # Lambda Slider
        self.lambda_label = ctk.CTkLabel(self.sidebar, text="Lambda (Làm mịn): 0.15")
        self.lambda_label.pack(pady=(20, 0))
        self.lambda_slider = ctk.CTkSlider(self.sidebar, from_=0.01, to=0.5, command=self.update_ui)
        self.lambda_slider.set(0.15)
        self.lambda_slider.pack(pady=10)

        self.btn_run = ctk.CTkButton(self.sidebar, text="XỬ LÝ ẢNH", fg_color="#2ecc71", command=self.process)
        self.btn_run.pack(pady=40)

        # Image Display Area
        self.display = ctk.CTkFrame(self)
        self.display.pack(side="right", expand=True, fill="both", padx=10, pady=10)
        self.display.grid_columnconfigure((0, 1), weight=1)
        self.display.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(self.display, text="ẢNH GỐC", font=("Arial", 16)).grid(row=0, column=0)
        ctk.CTkLabel(self.display, text="KẾT QUẢ (LIME)", font=("Arial", 16)).grid(row=0, column=1)

        self.lbl_before = ctk.CTkLabel(self.display, text="Chưa có ảnh")
        self.lbl_before.grid(row=1, column=0, padx=10, pady=10)
        self.lbl_after = ctk.CTkLabel(self.display, text="Chưa có kết quả")
        self.lbl_after.grid(row=1, column=1, padx=10, pady=10)

    def update_ui(self, _):
        self.gamma_label.configure(text=f"Gamma: {self.gamma_slider.get():.2f}")
        self.lambda_label.configure(text=f"Lambda: {self.lambda_slider.get():.2f}")

    def load_image(self):
        path = filedialog.askopenfilename()
        if path:
            self.input_image = cv2.imread(path)
            self.show_img(self.input_image, self.lbl_before)

    def show_img(self, img_bgr, label):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        w, h = img_pil.size
        scale = min(600/w, 600/h)
        new_size = (int(w*scale), int(h*scale))
        img_pil = img_pil.resize(new_size, Image.LANCZOS)
        photo = ctk.CTkImage(img_pil, size=new_size)
        label.configure(image=photo, text="")

    def process(self):
        if self.input_image is None: return
        self.btn_run.configure(text="ĐANG XỬ LÝ...", state="disabled")
        self.update()
        
        # Thực thi thuật toán LIME rút gọn (không Dual)
        im_normalized = self.input_image.astype(float) / 255.0
        L_initial = np.max(im_normalized, axis=-1)
        
        kernel = create_spacial_affinity_kernel(spatial_sigma=3)
        L_refined = refine_illumination_map_linear(
            L_initial, self.gamma_slider.get(), self.lambda_slider.get(), kernel
        )
        
        L_3d = np.repeat(L_refined[..., None], 3, axis=-1)
        enhanced = im_normalized / L_3d
        result = np.clip(enhanced * 255, 0, 255).astype("uint8")
        
        self.show_img(result, self.lbl_after)
        self.btn_run.configure(text="XỬ LÝ ẢNH", state="normal")

if __name__ == "__main__":
    LIMEApp().mainloop()