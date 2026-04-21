import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from tkinter import filedialog, messagebox
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.ndimage import convolve
from scipy.spatial import distance

# --- Các hàm thuật toán cốt lõi ---

def get_sparse_neighbor(p: int, n: int, m: int):
    i, j = p // m, p % m
    d = {}
    if i - 1 >= 0: d[(i - 1) * m + j] = (i - 1, j, 0)
    if i + 1 < n: d[(i + 1) * m + j] = (i + 1, j, 0)
    if j - 1 >= 0: d[i * m + j - 1] = (i, j - 1, 1)
    if j + 1 < m: d[i * m + j + 1] = (i, j + 1, 1)
    return d

def create_spacial_affinity_kernel(spatial_sigma: float, size: int = 15):
    kernel = np.zeros((size, size))
    center = size // 2
    for i in range(size):
        for j in range(size):
            dist = distance.euclidean((i, j), (center, center))
            kernel[i, j] = np.exp(-0.5 * (dist ** 2) / (spatial_sigma ** 2))
    return kernel

def compute_smoothness_weights(L: np.ndarray, x: int, kernel: np.ndarray, eps: float = 1e-3):
    Lp = cv2.Sobel(L, cv2.CV_64F, int(x == 1), int(x == 0), ksize=1)
    T = convolve(np.ones_like(L), kernel, mode='constant')
    T = T / (np.abs(convolve(Lp, kernel, mode='constant')) + eps)
    return T / (np.abs(Lp) + eps)

def refine_illumination_map_linear(L: np.ndarray, gamma: float, lambda_: float, kernel: np.ndarray, eps: float = 1e-3):
    wx = compute_smoothness_weights(L, x=1, kernel=kernel, eps=eps)
    wy = compute_smoothness_weights(L, x=0, kernel=kernel, eps=eps)
    n, m = L.shape
    L_1d = L.copy().flatten()
    row, column, data = [], [], []
    for p in range(n * m):
        diag = 0
        for q, (k, l, is_x) in get_sparse_neighbor(p, n, m).items():
            weight = wx[k, l] if is_x else wy[k, l]
            row.append(p); column.append(q); data.append(-weight)
            diag += weight
        row.append(p); column.append(p); data.append(diag)
    F = csr_matrix((data, (row, column)), shape=(n * m, n * m))
    A = diags([np.ones(n * m)], [0]) + lambda_ * F
    L_refined = spsolve(csr_matrix(A), L_1d).reshape((n, m))
    return np.clip(L_refined, eps, 1) ** gamma

def correct_underexposure(im: np.ndarray, gamma: float, lambda_: float, kernel: np.ndarray):
    L = np.max(im, axis=-1)
    L_refined = refine_illumination_map_linear(L, gamma, lambda_, kernel)
    L_3d = np.repeat(L_refined[..., None], 3, axis=-1)
    return im / L_3d

# --- Giao diện ứng dụng ---

class FinalApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("LLIE - LIME & DUAL Enhancer")
        self.geometry("1400x800")
        ctk.set_appearance_mode("dark")

        self.input_image = None

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=300)
        self.sidebar.pack(side="left", fill="y", padx=10, pady=10)
        
        ctk.CTkLabel(self.sidebar, text="BẢNG ĐIỀU KHIỂN", font=("Arial", 22, "bold")).pack(pady=20)
        ctk.CTkButton(self.sidebar, text="Chọn ảnh đầu vào", command=self.load_image).pack(pady=10, padx=20)

        # Chế độ xử lý (Fix lỗi Switch)
        self.mode_var = ctk.IntVar(value=1) # 1 là DUAL (On), 0 là LIME (Off)
        self.switch_dual = ctk.CTkSwitch(self.sidebar, text="Kích hoạt DUAL", variable=self.mode_var)
        self.switch_dual.pack(pady=20)

        # Thanh trượt Gamma
        self.gamma_label = ctk.CTkLabel(self.sidebar, text="Độ sáng (Gamma): 0.60")
        self.gamma_label.pack()
        self.gamma_slider = ctk.CTkSlider(self.sidebar, from_=0.1, to=1.5, command=self.update_ui)
        self.gamma_slider.set(0.6)
        self.gamma_slider.pack(pady=10, padx=20)

        # Thanh trượt Lambda
        self.lambda_label = ctk.CTkLabel(self.sidebar, text="Làm mịn (Lambda): 0.15")
        self.lambda_label.pack()
        self.lambda_slider = ctk.CTkSlider(self.sidebar, from_=0.01, to=0.5, command=self.update_ui)
        self.lambda_slider.set(0.15)
        self.lambda_slider.pack(pady=10, padx=20)

        self.btn_run = ctk.CTkButton(self.sidebar, text="BẮT ĐẦU XỬ LÝ", fg_color="#2ecc71", font=("Arial", 16, "bold"), command=self.process)
        self.btn_run.pack(pady=40, padx=20)

        # Display Area
        self.display = ctk.CTkFrame(self)
        self.display.pack(side="right", expand=True, fill="both", padx=10, pady=10)
        self.display.grid_columnconfigure((0, 1), weight=1)
        self.display.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(self.display, text="ẢNH GỐC", font=("Arial", 16, "bold")).grid(row=0, column=0, pady=10)
        ctk.CTkLabel(self.display, text="KẾT QUẢ XỬ LÝ", font=("Arial", 16, "bold")).grid(row=0, column=1, pady=10)

        self.lbl_before = ctk.CTkLabel(self.display, text="Chưa có ảnh")
        self.lbl_before.grid(row=1, column=0, padx=10, pady=10)
        self.lbl_after = ctk.CTkLabel(self.display, text="Sẵn sàng")
        self.lbl_after.grid(row=1, column=1, padx=10, pady=10)

    def update_ui(self, _):
        self.gamma_label.configure(text=f"Gamma: {self.gamma_slider.get():.2f}")
        self.lambda_label.configure(text=f"Lambda: {self.lambda_slider.get():.2f}")

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp")])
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
        photo = ctk.CTkImage(light_image=img_pil, size=new_size)
        label.configure(image=photo, text="")

    def process(self):
        if self.input_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return

        self.btn_run.configure(text="ĐANG XỬ LÝ...", state="disabled")
        self.update()

        try:
            im_norm = self.input_image.astype(float) / 255.0
            kernel = create_spacial_affinity_kernel(spatial_sigma=3)
            g = self.gamma_slider.get()
            l = self.lambda_slider.get()

            # Bước 1: Sửa thiếu sáng (LIME)
            under_corrected = correct_underexposure(im_norm, g, l, kernel)

            if self.mode_var.get() == 1:
                # Bước 2: DUAL (Sửa thừa sáng bằng ảnh nghịch đảo)
                inv_im = 1.0 - im_norm
                over_corrected_inv = correct_underexposure(inv_im, g, l, kernel)
                over_corrected = 1.0 - over_corrected_inv

                # Bước 3: Trộn đa phơi sáng (Exposure Fusion)
                merge_mertens = cv2.createMergeMertens()
                layers = [np.clip(x * 255, 0, 255).astype("uint8") for x in [im_norm, under_corrected, over_corrected]]
                res_fused = merge_mertens.process(layers)
                result = np.clip(res_fused * 255, 0, 255).astype("uint8")
            else:
                result = np.clip(under_corrected * 255, 0, 255).astype("uint8")
            
            self.show_img(result, self.lbl_after)
            messagebox.showinfo("Thành công", "Xử lý ảnh hoàn tất!")
        except Exception as e:
            messagebox.showerror("Lỗi hệ thống", f"Có lỗi xảy ra: {str(e)}")
        finally:
            self.btn_run.configure(text="BẮT ĐẦU XỬ LÝ", state="normal")

if __name__ == "__main__":
    app = FinalApp()
    app.mainloop()