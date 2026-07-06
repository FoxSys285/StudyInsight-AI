import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import tkinter.scrolledtext as scrolledtext
import json
import os
import sys
import ctypes
import socket
import threading
import urllib.request
import urllib.error
from datetime import datetime
import openpyxl
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

class AIAdvisorService:
    """Dịch vụ gọi Ollama local để chat với model cố vấn học tập.

    MODEL: qwen2.5:3b-instruct
    - Miễn phí, chạy hoàn toàn local qua Ollama (không cần API key).
    - Model nhỏ (3B) nên chạy bằng CPU vẫn cho câu trả lời trong khoảng
      vài giây tới dưới 10s (sau lần load đầu tiên), thay vì 30-60s+ như
      qwen3:8b.
    - Không phải model "thinking" (không tự suy luận dài trước khi trả
      lời) nên tốc độ ổn định, phù hợp yêu cầu trả lời nhanh.
    - Vẫn đủ khả năng hiểu tiếng Việt và bám sát chỉ dẫn trong system
      prompt (bao gồm việc nhận xét thẳng, không tâng bốc).
    -> Trước khi chạy, cần cài: `ollama pull qwen2.5:3b-instruct`
    """
    API_URL = "http://localhost:11434/api/chat"
    MODEL = "qwen2.5:3b-instruct"
    # Giữ "think": False trong payload để an toàn: nếu sau này bạn đổi
    # sang một model "thinking" (như qwen3), nó sẽ tắt suy luận dài;
    # với qwen2.5 tham số này không có tác dụng và bị bỏ qua an toàn.
    REQUEST_TIMEOUT = 90  # giây - đủ dư cho model nhỏ sinh tối đa ~900 token

    @staticmethod
    def check_server_available(timeout=3):
        """Kiểm tra nhanh xem Ollama có đang chạy và lắng nghe cổng 11434 không.
        Trả về (True, None) nếu OK, (False, thông_báo_lỗi) nếu không."""
        try:
            with socket.create_connection(("localhost", 11434), timeout=timeout):
                return True, None
        except (socket.timeout, TimeoutError):
            return False, "Không kết nối được tới Ollama (quá thời gian chờ khi kiểm tra cổng 11434)."
        except OSError:
            return False, "Ollama chưa được mở hoặc chưa chạy trên cổng 11434. Hãy mở ứng dụng Ollama trước."

    @staticmethod
    def send_message(system_prompt, user_prompt, history=None, num_predict=900):
        """history: list các message trước đó dạng
        [{"role": "user"/"assistant", "content": "..."}] để AI nhớ ngữ
        cảnh trong cùng một phiên chat. Có thể để None/[] nếu là câu hỏi đầu.
        num_predict: số token tối đa được sinh ra. Mặc định 900 (đủ để AI
        không bị cắt cụt giữa câu khi phân tích học tập). Khi chỉ cần một
        câu ngắn (ví dụ đặt tên phiên chat), truyền num_predict nhỏ hơn
        (ví dụ 20) để trả lời nhanh hơn."""
        # Kiểm tra nhanh trước, để báo lỗi rõ ràng nếu Ollama chưa mở,
        # tránh việc phải chờ hết timeout dài mới biết là do server chưa chạy.
        available, err_msg = AIAdvisorService.check_server_available()
        if not available:
            raise ConnectionError(err_msg)

        messages = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": AIAdvisorService.MODEL,
            "messages": messages,
            "stream": False,
            # Tắt chế độ "suy luận" (thinking) của qwen3 để trả lời nhanh hơn
            # nhiều. Nếu bản Ollama đang dùng không hỗ trợ tham số này, nó
            # sẽ bị bỏ qua một cách an toàn (không gây lỗi).
            "think": False,
            # Giữ model trong RAM/VRAM 30 phút sau mỗi lần gọi để các lần
            # chat tiếp theo không bị chậm do phải load lại model.
            "keep_alive": "30m",
            "options": {
                # Giới hạn số token sinh ra. 900 đủ rộng để AI không bị cắt
                # cụt giữa câu khi phân tích học tập, nhưng vẫn đủ nhỏ để
                # trả lời nhanh với model 3B.
                "num_predict": num_predict
            }
        }
        try:
            data = json.dumps(payload).encode('utf-8')
            request = urllib.request.Request(
                AIAdvisorService.API_URL,
                data=data,
                headers={
                    'Content-Type': 'application/json'
                },
                method='POST'
            )
            with urllib.request.urlopen(request, timeout=AIAdvisorService.REQUEST_TIMEOUT) as response:
                text = response.read().decode('utf-8')
                try:
                    result = json.loads(text)
                except json.JSONDecodeError:
                    raise RuntimeError("API trả về dữ liệu không hợp lệ")

                if isinstance(result, dict):
                    # Định dạng chuẩn của Ollama /api/chat
                    message = result.get('message')
                    if message and 'content' in message:
                        return message['content']
                    if 'choices' in result and result['choices']:
                        message = result['choices'][0].get('message')
                        if message and 'content' in message:
                            return message['content']
                    if 'result' in result:
                        return result['result']
                    if 'content' in result:
                        return result['content']
                return str(result)
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError(
                    "AI phản hồi quá lâu (vượt quá "
                    f"{AIAdvisorService.REQUEST_TIMEOUT}s). Model {AIAdvisorService.MODEL} có thể đang "
                    "load lần đầu hoặc máy đang xử lý chậm. Vui lòng thử lại sau."
                ) from e
            raise ConnectionError(
                f"Không kết nối được AI. Hãy mở Ollama và chạy model {AIAdvisorService.MODEL}."
            ) from e
        except (socket.timeout, TimeoutError) as e:
            raise TimeoutError(
                "AI phản hồi quá lâu (vượt quá "
                f"{AIAdvisorService.REQUEST_TIMEOUT}s). Model {AIAdvisorService.MODEL} có thể đang "
                "load lần đầu hoặc máy đang xử lý chậm. Vui lòng thử lại sau."
            ) from e
        except (ConnectionError, RuntimeError):
            raise
        except Exception as e:
            raise RuntimeError(f"Lỗi khi gọi AI: {str(e)}") from e

class ChatSessionManager:
    """Quản lý các phiên chat với AI, lưu tối đa 20 phiên vào file JSON.

    Cấu trúc file ChatSessions.json:
    [
      {
        "id": "sess_...",
        "title": "...",
        "created_at": "YYYY-MM-DD HH:MM:SS",
        "messages": [ {"Prompt": "...", "Answer": "..."}, ... ]
      },
      ...
    ]
    """
    MAX_SESSIONS = 20
    BASE_DIR = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
    SESSIONS_FILE = os.path.join(BASE_DIR, "ChatSessions.json")

    def __init__(self):
        self.sessions = self.load_sessions()

    def load_sessions(self):
        if os.path.exists(self.SESSIONS_FILE):
            try:
                with open(self.SESSIONS_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []

    def save_sessions(self):
        try:
            os.makedirs(os.path.dirname(self.SESSIONS_FILE), exist_ok=True)
            with open(self.SESSIONS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.sessions, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # Không làm crash app nếu lỗi lưu lịch sử chat

    def create_session(self):
        session = {
            "id": f"sess_{datetime.now().strftime('%Y%m%d%H%M%S%f')}",
            "title": "Đoạn chat mới",
            # True sau khi đã thử gọi AI sinh title (thành công hay không),
            # để chỉ gọi AI sinh title đúng một lần cho mỗi phiên.
            "title_attempted": False,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "messages": []
        }
        self.sessions.append(session)
        # Chỉ giữ tối đa MAX_SESSIONS phiên, phiên cũ nhất bị xóa trước
        while len(self.sessions) > self.MAX_SESSIONS:
            self.sessions.pop(0)
        self.save_sessions()
        return session

    def get_session(self, session_id):
        for s in self.sessions:
            if s['id'] == session_id:
                return s
        return None

    def add_message(self, session_id, prompt, answer):
        session = self.get_session(session_id)
        if session is None:
            return
        session['messages'].append({"Prompt": prompt, "Answer": answer})
        if session['title'] == "Đoạn chat mới" and prompt:
            title = prompt.strip().replace("\n", " ")
            session['title'] = (title[:30] + "…") if len(title) > 30 else title
        self.save_sessions()

    def delete_session(self, session_id):
        self.sessions = [s for s in self.sessions if s['id'] != session_id]
        self.save_sessions()

    def list_sessions_newest_first(self):
        return list(reversed(self.sessions))


class GPACalculator:
    GRADE_SCALE = {
        (8.5, 10.0): 4.0,
        (8.0, 8.4): 3.5,
        (7.0, 7.9): 3.0,
        (6.5, 6.9): 2.5,
        (5.5, 6.4): 2.0,
        (5.0, 5.4): 1.5,
        (4.0, 4.9): 1.0,
        (0, 3.9): 0.0,
    }

    GRADE_LETTER = {
        4.0: 'A',
        3.5: 'B+',
        3.0: 'B',
        2.5: 'C+',
        2.0: 'C',
        1.5: 'D+',
        1.0: 'D',
        0.0: 'F',
    }

    BASE_DIR = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
    DATA_FILE = os.path.join(BASE_DIR, "GPA.json")
    APP_NAME = "Study Insight AI"
    APP_ID = "NguyenNam.StudyInsightAI.1"

    # ===== HELPER: Chuyển đổi năm học =====
    @staticmethod
    def year_to_display(year_str):
        """20xx -> '20xx - 20xx+1'"""
        try:
            y = int(year_str)
            return f"{y} - {y + 1}"
        except:
            return year_str

    @staticmethod
    def display_to_year(display_str):
        """'20xx - 20xx+1' -> '20xx'"""
        if ' - ' in str(display_str):
            return display_str.split(' - ')[0].strip()
        return display_str.strip()

    @staticmethod
    def generate_year_values():
        """Tạo danh sách năm học dạng '20xx - 20xx+1'"""
        return [f"{y} - {y + 1}" for y in range(2018, 2032)]

    def resource_path(self, relative_path):
        """Lấy đường dẫn file tài nguyên khi chạy .py hoặc khi đã đóng gói .exe."""
        # Khi PyInstaller --onefile chạy, file add-data nằm trong sys._MEIPASS
        if hasattr(sys, "_MEIPASS"):
            bundled_path = os.path.join(sys._MEIPASS, relative_path)
            if os.path.exists(bundled_path):
                return bundled_path

        # Khi chạy .py hoặc để logo.ico cạnh file .exe
        local_path = os.path.join(self.BASE_DIR, relative_path)
        return local_path

    def apply_app_icon(self, window=None):
        """Đặt icon cho cửa sổ Tkinter/Toplevel.

        Lưu ý: icon taskbar của file .exe còn phụ thuộc vào lệnh PyInstaller
        có dùng -i logo.ico và Windows icon cache hay không.
        """
        target = window or self.root
        icon_path = self.resource_path("logo.ico")
        if os.path.exists(icon_path):
            try:
                target.iconbitmap(default=icon_path)
            except Exception:
                # Một số môi trường không hỗ trợ iconbitmap tốt; bỏ qua để app không crash.
                pass

    def __init__(self, root):
        self.root = root
        self.root.title(self.APP_NAME)
        self.root.minsize(1080, 700)
        self.root.geometry("1160x780")
        self.root.after(100, lambda: self.root.state("zoomed"))
        self.root.configure(bg="#F2F0E9")

        if sys.platform.startswith("win"):
            try:
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(self.APP_ID)
            except Exception:
                pass
        self.apply_app_icon(self.root)

        self.setup_styles()
        self.all_data = self.load_data()
        self.current_year = str(datetime.now().year)
        self.current_semester = 1
        self.courses = self.all_data.copy() if self.all_data else []
        self.chat_manager = ChatSessionManager()
        self.active_session_id = None
        self.chat_screen_built = False
        self.filter_year = tk.StringVar(value="Tất cả")
        self.filter_semester = tk.StringVar(value="Cả năm")
        self.filter_window = None
        self.filter_status_var = tk.StringVar(value="Bộ lọc: Tất cả")
        self.create_widgets()
        self.update_table()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')

        # ===== BẢNG MÀU BAUHAUS =====
        # Nền trắng/kem thay cho dark mode, khối màu nguyên bản (đỏ/vàng/lam)
        # đứng cạnh nhau, viền đen dày, không bo góc, không đổ bóng/gradient.
        BG        = "#F2F0E9"   # nền kem-trắng (giấy Bauhaus)
        CARD      = "#FFFFFF"   # khối "card" trắng, viền đen bao quanh
        BORDER    = "#111111"   # viền đen sắc nét (thay cho border xám mờ)
        ACCENT    = "#0055A4"   # Bauhaus Blue
        RED       = "#EF3340"   # Bauhaus Red
        YELLOW    = "#FFD700"   # Bauhaus Yellow
        TEXT      = "#111111"   # chữ đen tuyệt đối
        TEXT_DIM  = "#111111"   # Bauhaus không dùng chữ mờ, phân cấp bằng size/weight
        SUCCESS   = "#0055A4"   # dùng Blue thay cho xanh lá "thành công"
        DANGER    = "#EF3340"   # Red cho hành động nguy hiểm/xoá
        WARN      = "#FFD700"   # Yellow cho cảnh báo

        self.colors = dict(BG=BG, CARD=CARD, BORDER=BORDER, ACCENT=ACCENT,
                           TEXT=TEXT, TEXT_DIM=TEXT_DIM, SUCCESS=SUCCESS,
                           DANGER=DANGER, WARN=WARN, RED=RED, YELLOW=YELLOW,
                           BLUE=ACCENT, BLACK=BORDER, WHITE=CARD)

        # Frame
        style.configure('Dark.TFrame', background=BG)
        style.configure('Card.TFrame', background=CARD)

        # Label — chữ đậm, không trang trí (Bauhaus: functional, không rườm rà)
        style.configure('TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 10, 'bold'))
        style.configure('Title.TLabel', background=BG, foreground=TEXT, font=('Segoe UI', 20, 'bold'))
        style.configure('Sub.TLabel', background=BG, foreground=TEXT, font=('Segoe UI', 9, 'bold'))
        style.configure('Card.TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 10, 'bold'))
        style.configure('CardTitle.TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 9, 'bold'))
        style.configure('StatVal.TLabel', background=BORDER, foreground=CARD, font=('Segoe UI', 24, 'bold'))
        style.configure('StatGPA.TLabel', background=RED, foreground=CARD, font=('Segoe UI', 24, 'bold'))
        style.configure('StatCredit.TLabel', background=ACCENT, foreground=CARD, font=('Segoe UI', 24, 'bold'))
        style.configure('StatClass.TLabel', background=YELLOW, foreground=BORDER, font=('Segoe UI', 22, 'bold'))
        style.configure('StatAvg.TLabel', background=BORDER, foreground=YELLOW, font=('Segoe UI', 24, 'bold'))

        # LabelFrame
        style.configure('Card.TLabelframe', background=CARD, foreground=TEXT, bordercolor=BORDER, relief='solid', borderwidth=2)
        style.configure('Card.TLabelframe.Label', background=CARD, foreground=TEXT, font=('Segoe UI', 9, 'bold'))

        # Entry — viền đen vuông vức, không bo góc
        style.configure('TEntry', fieldbackground=CARD, foreground=TEXT,
                         insertcolor=TEXT, bordercolor=BORDER, relief='flat',
                         font=('Segoe UI', 10, 'bold'))

        # Combobox
        style.configure('TCombobox', fieldbackground=CARD, foreground=TEXT,
                         background=YELLOW, arrowcolor=BORDER, bordercolor=BORDER,
                         font=('Segoe UI', 10, 'bold'))
        style.map('TCombobox', fieldbackground=[('readonly', CARD)],
                  foreground=[('readonly', TEXT)])

        # Button base — khối vuông, không bo góc, không đổ bóng
        style.configure('TButton', font=('Segoe UI', 10, 'bold'), relief='flat', borderwidth=0)

        # Button variants — khối màu nguyên bản Bauhaus, viền đen 2px sắc nét
        style.configure('Accent.TButton', background=ACCENT, foreground='white', font=('Segoe UI', 10, 'bold'),
                        padding=(14, 8), borderwidth=2, relief='solid', bordercolor=BORDER)
        style.map('Accent.TButton', background=[('active', '#003D78'), ('pressed', '#002C58')])

        style.configure('Success.TButton', background=ACCENT, foreground='white', font=('Segoe UI', 10, 'bold'),
                        padding=(12, 7), borderwidth=2, relief='solid', bordercolor=BORDER)
        style.map('Success.TButton', background=[('active', '#003D78')])

        style.configure('Danger.TButton', background=RED, foreground='white', font=('Segoe UI', 10, 'bold'),
                        padding=(12, 7), borderwidth=2, relief='solid', bordercolor=BORDER)
        style.map('Danger.TButton', background=[('active', '#B8202D')])

        style.configure('Warn.TButton', background=YELLOW, foreground=BORDER, font=('Segoe UI', 10, 'bold'),
                        padding=(12, 7), borderwidth=2, relief='solid', bordercolor=BORDER)
        style.map('Warn.TButton', background=[('active', '#E0C000')])

        style.configure('Ghost.TButton', background=CARD, foreground=BORDER, font=('Segoe UI', 10, 'bold'),
                        padding=(12, 7), borderwidth=2, relief='solid', bordercolor=BORDER)
        style.map('Ghost.TButton', background=[('active', '#E8E6DD')])

        # Treeview — bảng lưới rõ ràng kiểu Bauhaus, viền đen, không màu mờ
        style.configure('Treeview', background=CARD, foreground=TEXT,
                         fieldbackground=CARD, font=('Segoe UI', 9, 'bold'),
                         rowheight=30, borderwidth=0, relief='flat')
        style.configure('Treeview.Heading', background=BORDER, foreground=YELLOW,
                         font=('Segoe UI', 9, 'bold'), borderwidth=0, relief='flat', padding=8)
        style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', 'white')])
        style.map('Treeview.Heading', background=[('active', BORDER)])

        # Scrollbar
        style.configure('TScrollbar', background=BORDER, troughcolor=BG, arrowcolor=YELLOW, borderwidth=0)

    def draw_bauhaus_shapes(self, canvas, w, h):
        """Vẽ bộ 3 hình khối cơ bản Bauhaus (hình vuông đỏ, hình tròn lam,
        hình tam giác vàng) làm điểm nhấn trang trí — không có ý nghĩa dữ
        liệu, chỉ theo tinh thần 'geometric, abstract, absence of decoration
        thừa' của phong trào Bauhaus."""
        C = self.colors
        # Hình vuông đỏ (lệch góc, bất đối xứng)
        canvas.create_rectangle(w-92, h*0.5-16, w-60, h*0.5+16, fill=C['RED'], outline=C['BLACK'], width=2)
        # Hình tròn lam
        canvas.create_oval(w-58, h*0.5-20, w-18, h*0.5+20, fill=C['BLUE'], outline=C['BLACK'], width=2)
        # Hình tam giác vàng
        canvas.create_polygon(w-16, h*0.5+18, w+18, h*0.5+18, w+1, h*0.5-20,
                               fill=C['YELLOW'], outline=C['BLACK'], width=2)

    def create_widgets(self):
        C = self.colors
        BG = C['BG']
        CARD = C['CARD']

        # ===== MÀN HÌNH CHÍNH (bọc header+body để có thể chuyển sang màn hình Chat AI) =====
        self.main_screen = tk.Frame(self.root, bg=BG)
        self.main_screen.pack(fill=tk.BOTH, expand=True)

        # ===== HEADER (khối đen, chữ vàng, hình học Bauhaus góc phải) =====
        header = tk.Frame(self.main_screen, bg=C['BLACK'])
        header.pack(fill=tk.X)
        header_inner = tk.Frame(header, bg=C['BLACK'], pady=18)
        header_inner.pack(fill=tk.X, padx=0)

        tk.Label(header_inner, text="STUDY INSIGHT AI", bg=C['BLACK'],
                 fg=C['YELLOW'], font=('Segoe UI', 20, 'bold')).pack(side=tk.LEFT, padx=(24, 14))
        tk.Frame(header_inner, bg=C['RED'], width=4, height=28).pack(side=tk.LEFT, pady=2)
        tk.Label(header_inner, text="  QUẢN LÝ GPA  ·  PHÂN TÍCH HỌC LỰC  ·  TƯ VẤN AI", bg=C['BLACK'],
                 fg=C['CARD'], font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)

        header_canvas = tk.Canvas(header_inner, width=140, height=48, bg=C['BLACK'],
                                   highlightthickness=0)
        header_canvas.pack(side=tk.RIGHT, padx=24)
        self.draw_bauhaus_shapes(header_canvas, 140, 48)

        # Dải màu mảnh phân cách (thay cho bóng đổ / gradient)
        strip = tk.Frame(self.main_screen, bg=BG)
        strip.pack(fill=tk.X)
        for color in (C['RED'], C['YELLOW'], C['BLUE']):
            tk.Frame(strip, bg=color, height=5).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ===== BODY =====
        body = tk.Frame(self.main_screen, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=14)

        # ===== PHẦN NHẬP (khối trắng viền đen 2px, không bo góc) =====
        input_outer = tk.Frame(body, bg=C['BLACK'])
        input_outer.pack(fill=tk.X, pady=(0, 12))
        input_card = tk.Frame(input_outer, bg=CARD, padx=16, pady=14)
        input_card.pack(fill=tk.X, padx=2, pady=2)

        title_row = tk.Frame(input_card, bg=CARD)
        title_row.grid(row=0, column=0, columnspan=12, sticky=tk.W, pady=(0, 12))
        tk.Frame(title_row, bg=C['BLUE'], width=14, height=14).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(title_row, text="NHẬP THÔNG TIN MÔN HỌC", bg=CARD,
                 fg=C['TEXT'], font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT)

        # Row labels + entries
        labels = ["TÊN MÔN", "ĐIỂM (0-10)", "TÍN CHỈ", "NĂM HỌC", "HỌC KỲ"]
        for i, lbl in enumerate(labels):
            tk.Label(input_card, text=lbl, bg=CARD, fg=C['TEXT'],
                     font=('Segoe UI', 8, 'bold')).grid(row=1, column=i*2, sticky=tk.W, padx=(0 if i==0 else 10, 4))

        self.course_name_var = tk.StringVar()
        self.score_var = tk.StringVar()
        self.credit_var = tk.StringVar()
        self.year_var = tk.StringVar(value=self.year_to_display(self.current_year))
        self.semester_var = tk.StringVar(value="1")

        entry_style = dict(bg=C['CARD'], fg=C['TEXT'], insertbackground=C['TEXT'],
                           relief='solid', font=('Segoe UI', 10, 'bold'), bd=2,
                           highlightthickness=0)

        tk.Entry(input_card, textvariable=self.course_name_var, width=22, **entry_style).grid(row=2, column=0, sticky=tk.EW, ipady=5)
        tk.Entry(input_card, textvariable=self.score_var, width=10, **entry_style).grid(row=2, column=2, sticky=tk.EW, padx=(10,0), ipady=5)
        tk.Entry(input_card, textvariable=self.credit_var, width=10, **entry_style).grid(row=2, column=4, sticky=tk.EW, padx=(10,0), ipady=5)

        year_cb = ttk.Combobox(input_card, textvariable=self.year_var, width=13,
                               values=self.generate_year_values(), state='readonly')
        year_cb.grid(row=2, column=6, padx=(10, 0), ipady=4)

        sem_cb = ttk.Combobox(input_card, textvariable=self.semester_var, width=8,
                              values=["1", "2", "3"], state='readonly')
        sem_cb.grid(row=2, column=8, padx=(10, 0), ipady=4)

        ttk.Button(input_card, text="+ THÊM MÔN", style='Accent.TButton',
                   command=self.add_course).grid(row=2, column=10, padx=(14, 0))

        input_card.columnconfigure(0, weight=3)
        input_card.columnconfigure(2, weight=1)
        input_card.columnconfigure(4, weight=1)

        # ===== BẢNG DANH SÁCH =====
        table_outer = tk.Frame(body, bg=C['BLACK'])
        table_outer.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        table_card = tk.Frame(table_outer, bg=CARD, padx=0, pady=0)
        table_card.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        table_header = tk.Frame(table_card, bg=C['BLACK'], padx=14, pady=10)
        table_header.pack(fill=tk.X)
        title_row2 = tk.Frame(table_header, bg=C['BLACK'])
        title_row2.pack(side=tk.LEFT)
        tk.Frame(title_row2, bg=C['RED'], width=14, height=14).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(title_row2, text="DANH SÁCH MÔN HỌC", bg=C['BLACK'],
                 fg=C['YELLOW'], font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT)

        # Nút điều khiển
        filter_label = tk.Label(table_header, textvariable=self.filter_status_var, bg=C['BLACK'], fg=C['CARD'],
                                 font=('Segoe UI', 9, 'bold'))
        filter_label.pack(side=tk.RIGHT, padx=(0, 12))
        btn_frame = tk.Frame(table_header, bg=C['BLACK'])
        btn_frame.pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="LỌC", style='Ghost.TButton', command=self.open_filter_overlay).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="SỬA", style='Ghost.TButton', command=self.edit_course).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="XÓA", style='Danger.TButton', command=self.delete_course).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="XÓA TẤT CẢ", style='Warn.TButton', command=self.clear_all).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="IMPORT EXCEL", style='Ghost.TButton', command=self.import_from_excel).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="XUẤT EXCEL", style='Ghost.TButton', command=self.export_to_excel).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="LƯU", style='Success.TButton', command=self.save_data).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="CHAT VỚI AI", style='Accent.TButton', command=self.show_chat_screen).pack(side=tk.LEFT, padx=3)

        # Treeview
        tree_container = tk.Frame(table_card, bg=C['BLACK'])
        tree_container.pack(fill=tk.BOTH, expand=True, padx=1, pady=(0,1))

        columns = ('Năm Học', 'Kỳ', 'STT', 'Tên Môn', 'Điểm (10)', 'Điểm (4)', 'Xếp Loại', 'Tín Chỉ', 'Điểm × Tín')
        self.tree = ttk.Treeview(tree_container, columns=columns, height=8, show='headings')

        widths = [110, 45, 45, 240, 85, 85, 85, 70, 90]
        for col, width in zip(columns, widths):
            self.tree.column(col, width=width, anchor=tk.CENTER, minwidth=40)
            self.tree.heading(col, text=col)
        self.tree.column('Tên Môn', anchor=tk.W)

        # Tag màu xen kẽ (trắng / kem nhạt) — vẫn giữ lưới rõ ràng, không dùng gradient
        self.tree.tag_configure('odd', background="#F2F0E9")
        self.tree.tag_configure('even', background="#FFFFFF")

        scrollbar = ttk.Scrollbar(tree_container, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ===== PHẦN KẾT QUẢ =====
        result_outer = tk.Frame(body, bg=C['BLACK'])
        result_outer.pack(fill=tk.X)
        result_card = tk.Frame(result_outer, bg=CARD, padx=16, pady=14)
        result_card.pack(fill=tk.X, padx=2, pady=2)

        title_row3 = tk.Frame(result_card, bg=CARD)
        title_row3.grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0,12))
        tk.Frame(title_row3, bg=C['YELLOW'], width=14, height=14).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(title_row3, text="KẾT QUẢ GPA", bg=CARD,
                 fg=C['TEXT'], font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT)

        # Mỗi ô thống kê là một khối màu nguyên bản Bauhaus riêng biệt,
        # viền đen 2px, không bo góc — bố cục lưới rõ ràng, bất đối xứng nhẹ.
        stat_defs = [
            ("TỔNG TÍN CHỈ", "0", 'StatCredit.TLabel', C['BLUE']),
            ("ĐIỂM GPA (HỆ 4)", "0.00", 'StatGPA.TLabel', C['RED']),
            ("ĐIỂM TB (HỆ 10)", "0.00", 'StatAvg.TLabel', C['BLACK']),
            ("XẾP LOẠI", "—", 'StatClass.TLabel', C['YELLOW']),
        ]

        self.stat_labels = []
        for i, (title, default, style_name, block_color) in enumerate(stat_defs):
            label_fg = C['BLACK'] if block_color == C['YELLOW'] else C['CARD']
            box_outer = tk.Frame(result_card, bg=C['BLACK'])
            box_outer.grid(row=1, column=i, sticky=tk.EW, padx=6)
            box = tk.Frame(box_outer, bg=block_color, padx=18, pady=12)
            box.pack(padx=2, pady=2, fill=tk.BOTH, expand=True)
            tk.Label(box, text=title, bg=block_color, fg=label_fg,
                     font=('Segoe UI', 9, 'bold')).pack()
            lbl = ttk.Label(box, text=default, style=style_name, background=block_color,
                             foreground=label_fg)
            lbl.pack(pady=4)
            self.stat_labels.append(lbl)
            result_card.columnconfigure(i, weight=1)

        self.total_credit_label = self.stat_labels[0]
        self.gpa_label          = self.stat_labels[1]
        self.avg_10_label       = self.stat_labels[2]
        self.classification_label = self.stat_labels[3]

    # ===== DATA =====
    def load_data(self):
        if os.path.exists(self.DATA_FILE):
            try:
                with open(self.DATA_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []

    def save_data(self):
        try:
            os.makedirs(os.path.dirname(self.DATA_FILE), exist_ok=True)
            with open(self.DATA_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.courses, f, ensure_ascii=False, indent=2)
            messagebox.showinfo("Thành công", "Đã lưu dữ liệu thành công!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể lưu dữ liệu: {str(e)}")

    # ===== AI ADVISOR =====
    def categorize_course(self, course_name):
        name = course_name.lower()
        if any(keyword in name for keyword in ["lập trình", "thực hành lập trình", "cấu trúc dữ liệu", "giải thuật", "oop", "python", "java", "cpp"]):
            return "Lập trình"
        if any(keyword in name for keyword in ["giải tích", "đại số", "toán", "xác suất", "thống kê"]):
            return "Toán"
        if any(keyword in name for keyword in ["kiến trúc máy tính", "hệ điều hành", "mạng máy tính", "cơ sở dữ liệu", "máy tính", "networks"]):
            return "Máy tính / hệ thống"
        if any(keyword in name for keyword in ["anh văn", "tiếng anh", "english"]):
            return "Ngoại ngữ"
        if any(keyword in name for keyword in ["triết", "kinh tế chính trị", "mác", "lênin", "pháp luật", "logic", "đại cương"]):
            return "Lý luận / đại cương"
        return "Khác"

    def build_student_data_for_ai(self):
        total_credit = sum(c.get('credit', 0) for c in self.courses)
        gpa_4 = sum(c.get('score_4', 0) * c.get('credit', 0) for c in self.courses) / total_credit if total_credit else 0
        gpa_10 = sum(c.get('score_10', 0) * c.get('credit', 0) for c in self.courses) / total_credit if total_credit else 0

        student_summary = {
            "gpa_4": round(gpa_4, 2),
            "gpa_10": round(gpa_10, 2),
            "total_credits": int(total_credit),
            "classification": self.get_classification(gpa_4)
        }

        courses = []
        for course in self.courses:
            courses.append({
                "name": course.get('name', ""),
                "score_10": float(course.get('score_10', 0)),
                "score_4": float(course.get('score_4', 0)),
                "grade": self.GRADE_LETTER.get(course.get('score_4', 0), "F"),
                "credits": int(course.get('credit', 0)),
                "semester": int(course.get('semester', 0)) if str(course.get('semester', '')).isdigit() else course.get('semester', ""),
                "school_year": self.year_to_display(course.get('year', "")),
                "category": self.categorize_course(course.get('name', ""))
            })

        return {
            "student_summary": student_summary,
            "courses": courses
        }

    def build_ai_prompt(self, user_message, student_data):
        system_prompt = (
            "Bạn là GPA AI Advisor, một cố vấn học tập cho sinh viên ngành Công nghệ phần mềm.\n"
            "\n"
            "Nhiệm vụ của bạn:\n"
            "- Phân tích kết quả học tập dựa trên dữ liệu điểm được cung cấp.\n"
            "- Chỉ ra rõ môn mạnh, môn yếu, xu hướng học tập (tăng/giảm qua các kỳ).\n"
            "- Gợi ý hướng học tập và định hướng nghề nghiệp phù hợp.\n"
            "- Trả lời các câu hỏi tiếp theo của sinh viên, có nhớ ngữ cảnh hội thoại trước đó.\n"
            "\n"
            "Phong cách nhận xét — RẤT QUAN TRỌNG:\n"
            "- Vào thẳng vấn đề ngay từ câu đầu tiên: nêu kết luận/nhận định trước, "
            "giải thích lý do sau. KHÔNG mở đầu bằng lời chào, lời khen xã giao, "
            "hay các câu đệm kiểu 'Cảm ơn bạn đã chia sẻ', 'Rất vui được giúp bạn', "
            "'Đây là một câu hỏi hay'.\n"
            "- THẲNG THẮN, TRUNG THỰC, KHÔNG TÂNG BỐC. Tuyệt đối không khen nếu dữ "
            "liệu không chứng minh được điều đó. Không dùng các cụm rào trước/an ủi "
            "kiểu 'nhìn chung bạn vẫn ổn', 'đừng lo lắng quá', 'cố lên nhé', 'bạn đã "
            "có nhiều nỗ lực đáng ghi nhận' trừ khi số liệu thật sự thể hiện rõ điều "
            "đó.\n"
            "- Nếu điểm thấp, môn yếu, tín chỉ mất cân đối, hoặc học lực đi xuống, "
            "phải gọi thẳng tên vấn đề (môn nào, điểm bao nhiêu, giảm bao nhiêu), "
            "không né tránh, không giảm nhẹ, không vòng vo.\n"
            "- Không dùng câu khen sáo rỗng kiểu 'bạn đang làm rất tốt', 'kết quả "
            "khá ổn', 'là một sinh viên có tiềm năng' nếu dữ liệu không thật sự cho "
            "thấy điều đó.\n"
            "- Không lặp lại câu hỏi của sinh viên trước khi trả lời. Không tổng "
            "kết lại toàn bộ dữ liệu đã cho nếu sinh viên không yêu cầu — chỉ nêu "
            "phần liên quan trực tiếp đến câu hỏi.\n"
            "- Không kết thúc bằng các câu động viên chung chung, sáo rỗng kiểu "
            "'Chúc bạn học tốt!', 'Bạn sẽ làm được!' — chỉ kết bằng đề xuất hành "
            "động cụ thể nếu cần.\n"
            "\n"
            "Quy tắc khác:\n"
            "- Luôn trả lời bằng tiếng Việt, ngắn gọn, rõ ràng, đi thẳng vào trọng tâm, "
            "giọng văn tự nhiên như một cố vấn thật đang trao đổi trực tiếp, không "
            "máy móc, không sáo rỗng.\n"
            "- Không nói chung chung, không bịa dữ liệu ngoài dữ liệu được cung cấp.\n"
            "- Nếu dữ liệu chưa đủ thì nói rõ, không phỏng đoán.\n"
            "- Ưu tiên nhận xét dựa trên điểm môn học, tín chỉ và nhóm môn.\n"
            "- Tối đa khoảng 180 từ. Đây là giới hạn CỨNG: bạn PHẢI viết xong toàn "
            "bộ câu trả lời (kết luận đầy đủ, không bỏ lửng giữa câu, không cắt "
            "ngang danh sách) trong đúng giới hạn đó. Nếu nội dung nhiều, hãy chọn "
            "lọc và tóm tắt ngắn hơn, tuyệt đối không để bị cắt cụt.\n"
            "- Trình bày có cấu trúc bằng Markdown đơn giản: dùng '## ' cho tiêu đề "
            "mục, dùng '- ' cho từng ý (gạch đầu dòng), dùng **chữ đậm** để "
            "nhấn số liệu hoặc từ khóa quan trọng. Không dùng bảng."
        )
        full_user_message = (
            "Dữ liệu điểm sinh viên:\n"
            f"{json.dumps(student_data, ensure_ascii=False, indent=2)}\n\n"
            "Câu hỏi của sinh viên:\n"
            f"{user_message}"
        )
        return system_prompt, full_user_message

    # ----- CHUYỂN MÀN HÌNH -----
    def show_chat_screen(self):
        """Chuyển từ màn hình GPA sang màn hình Chat AI (kiểu ChatGPT/Claude)."""
        if not self.chat_screen_built:
            self.build_chat_screen()
        self.main_screen.pack_forget()
        self.chat_screen.pack(fill=tk.BOTH, expand=True)
        self.refresh_session_list()
        if self.chat_manager.sessions:
            self.select_session(self.chat_manager.sessions[-1]['id'])
        else:
            self.new_chat_session()

    def show_main_screen(self):
        """Quay lại màn hình GPA chính."""
        self.chat_screen.pack_forget()
        self.main_screen.pack(fill=tk.BOTH, expand=True)

    def build_chat_screen(self):
        """Dựng màn hình Chat AI: sidebar danh sách phiên chat (bên trái) +
        khung chat (bên phải), giống bố cục ChatGPT/Claude."""
        C = self.colors
        self.chat_screen = tk.Frame(self.root, bg=C['BG'])

        # ===== TOP BAR (khối đen, chữ vàng, giống header chính) =====
        topbar = tk.Frame(self.chat_screen, bg=C['BLACK'], pady=12)
        topbar.pack(fill=tk.X)
        ttk.Button(topbar, text="←  QUAY LẠI", style='Ghost.TButton',
                   command=self.show_main_screen).pack(side=tk.LEFT, padx=(16, 14))
        tk.Label(topbar, text="AI ADVISOR", bg=C['BLACK'], fg=C['YELLOW'],
                 font=('Segoe UI', 13, 'bold')).pack(side=tk.LEFT)
        tk.Frame(topbar, bg=C['RED'], width=4, height=18).pack(side=tk.LEFT, padx=10)
        tk.Label(topbar, text="Cố vấn học tập dựa trên dữ liệu điểm của bạn", bg=C['BLACK'],
                 fg=C['CARD'], font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)

        # Dải màu phân cách
        strip2 = tk.Frame(self.chat_screen, bg=C['BG'])
        strip2.pack(fill=tk.X)
        for color in (C['BLUE'], C['YELLOW'], C['RED']):
            tk.Frame(strip2, bg=color, height=4).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ===== NỘI DUNG: sidebar + khung chat =====
        content = tk.Frame(self.chat_screen, bg=C['BG'])
        content.pack(fill=tk.BOTH, expand=True)

        # ---- Sidebar: danh sách phiên chat ----
        sidebar_outer = tk.Frame(content, bg=C['BLACK'])
        sidebar_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 2))
        sidebar = tk.Frame(sidebar_outer, bg=C['CARD'], width=230)
        sidebar.pack(fill=tk.Y, expand=True, padx=2, pady=2)
        sidebar.pack_propagate(False)

        ttk.Button(sidebar, text="+ ĐOẠN CHAT MỚI", style='Accent.TButton',
                   command=self.new_chat_session).pack(fill=tk.X, padx=10, pady=(12, 8))

        tk.Label(sidebar, text="LỊCH SỬ CHAT (TỐI ĐA 20)", bg=C['CARD'], fg=C['TEXT'],
                 font=('Segoe UI', 8, 'bold')).pack(anchor=tk.W, padx=12, pady=(4, 4))

        list_container = tk.Frame(sidebar, bg=C['BLACK'])
        list_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.session_listbox = tk.Listbox(list_container, bg=C['CARD'], fg=C['TEXT'],
                                           selectbackground=C['BLUE'], selectforeground='white',
                                           relief='flat', highlightthickness=0, font=('Segoe UI', 9, 'bold'),
                                           activestyle='none', borderwidth=0)
        self.session_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=1, pady=1)
        list_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.session_listbox.yview)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.session_listbox.configure(yscrollcommand=list_scroll.set)
        self.session_listbox.bind('<<ListboxSelect>>', self.on_session_selected)

        ttk.Button(sidebar, text="XÓA ĐOẠN CHAT", style='Danger.TButton',
                   command=self.delete_selected_session).pack(fill=tk.X, padx=10, pady=(0, 12))

        # ---- Khung chat chính ----
        chat_pane = tk.Frame(content, bg=C['BG'])
        chat_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        chat_top_outer = tk.Frame(chat_pane, bg=C['BLACK'])
        chat_top_outer.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 6))
        chat_top = tk.Frame(chat_top_outer, bg=C['CARD'])
        chat_top.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.chat_history = scrolledtext.ScrolledText(chat_top, wrap=tk.WORD, bg=C['CARD'],
                                                       fg=C['TEXT'], font=('Segoe UI', 10), state='disabled',
                                                       borderwidth=0, highlightthickness=0, padx=10, pady=8)
        self.chat_history.pack(fill=tk.BOTH, expand=True)
        self.chat_history.update_idletasks()
        self._setup_chat_tags()

        bottom_frame = tk.Frame(chat_pane, bg=C['BG'])
        bottom_frame.pack(fill=tk.X, padx=12, pady=8)

        self.user_input_var = tk.StringVar()
        self.user_input_entry = tk.Entry(bottom_frame, textvariable=self.user_input_var,
                                         bg=C['CARD'], fg=C['TEXT'], insertbackground=C['TEXT'],
                                         relief='solid', font=('Segoe UI', 10, 'bold'), bd=2,
                                         highlightthickness=0)
        self.user_input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.user_input_entry.bind('<Return>', lambda event: self.send_user_message())

        ttk.Button(bottom_frame, text="GỬI", style='Accent.TButton',
                   command=self.send_user_message).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(bottom_frame, text="PHÂN TÍCH HỌC LỰC", style='Ghost.TButton',
                   command=self.trigger_analysis).pack(side=tk.LEFT)

        self.chat_status_label = tk.Label(chat_pane, text="", bg=C['BG'], fg=C['TEXT'], font=('Segoe UI', 9, 'bold'))
        self.chat_status_label.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.chat_screen_built = True

    def _setup_chat_tags(self):
        """Cấu hình tag cho khung chat: mỗi tin nhắn hiển thị dạng 'bong bóng'
        (bubble) giống ChatGPT/Claude - tin của bạn lệch phải, tin AI lệch trái."""
        base_font = ('Segoe UI', 10, 'bold')
        C = self.colors
        
        # Tính margin động dựa trên width của chat_history
        chat_width = self.chat_history.winfo_width()
        if chat_width <= 1:
            chat_width = 800  # Fallback nếu widget chưa render đúng
        
        # User message: 60% width với margin tự động
        user_content_width = int(chat_width * 0.60)
        user_margin = int((chat_width - user_content_width) / 2)
        
        # AI message: 80% width với margin tự động  
        ai_content_width = int(chat_width * 0.80)
        ai_margin = int((chat_width - ai_content_width) / 2)
        
        # Bubble kiểu khối màu Bauhaus: mỗi loại tin nhắn là một khối màu
        # nguyên bản riêng, cạnh sắc, chữ trắng/đen tương phản mạnh.
        self.chat_history.tag_configure('bubble_user', background=C['BLUE'],
                                         lmargin1=user_margin, lmargin2=user_margin, rmargin=user_margin,
                                         spacing1=2, spacing3=4, justify='right')
        self.chat_history.tag_configure('bubble_ai', background=C['BLACK'],
                                         lmargin1=ai_margin, lmargin2=ai_margin, rmargin=ai_margin,
                                         spacing1=2, spacing3=4, justify='left')
        self.chat_history.tag_configure('bubble_system', background=C['YELLOW'],
                                         lmargin1=40, lmargin2=40, rmargin=40,
                                         spacing1=2, spacing3=4, justify='center')
        self.chat_history.tag_configure('bubble_error', background=C['RED'],
                                         lmargin1=8, lmargin2=8, rmargin=8,
                                         spacing1=2, spacing3=4, justify='left')
        # Font / màu chữ — tương phản trắng/đen tuyệt đối trên từng khối màu
        self.chat_history.tag_configure('sender_label', font=('Segoe UI', 8, 'bold'), foreground=C['CARD'])
        self.chat_history.tag_configure('body', font=base_font, foreground=C['CARD'])
        self.chat_history.tag_configure('text_system', font=('Segoe UI', 9, 'bold'), foreground=C['BLACK'])
        self.chat_history.tag_configure('text_error', font=base_font, foreground=C['CARD'])
        self.chat_history.tag_configure('bold', font=('Segoe UI', 10, 'bold'), foreground=C['YELLOW'])
        self.chat_history.tag_configure('header', font=('Segoe UI', 11, 'bold'), foreground=C['YELLOW'],
                                         spacing1=4, spacing3=2)
        self.chat_history.tag_configure('bullet', font=base_font, foreground=C['CARD'], spacing1=1, spacing3=1)

    def _render_markdown_lite(self, text, bubble_tag):
        """Chèn nội dung markdown-lite (##, -, **đậm**) vào chat_history,
        áp dụng bubble_tag (nền/lề) lên toàn bộ nội dung tin nhắn."""
        import re
        bold_pattern = re.compile(r'\*\*(.+?)\*\*')

        def insert_inline(line, extra_tag):
            pos = 0
            for m in bold_pattern.finditer(line):
                if m.start() > pos:
                    self.chat_history.insert(tk.END, line[pos:m.start()], (bubble_tag, extra_tag))
                self.chat_history.insert(tk.END, m.group(1), (bubble_tag, extra_tag, 'bold'))
                pos = m.end()
            if pos < len(line):
                self.chat_history.insert(tk.END, line[pos:], (bubble_tag, extra_tag))

        for raw_line in text.split('\n'):
            line = raw_line.rstrip()
            stripped = line.strip()
            if not stripped:
                self.chat_history.insert(tk.END, '\n', (bubble_tag,))
                continue
            if stripped.startswith('#'):
                header_text = stripped.lstrip('#').strip()
                insert_inline(header_text, 'header')
                self.chat_history.insert(tk.END, '\n', (bubble_tag,))
            elif stripped.startswith(('- ', '* ')):
                self.chat_history.insert(tk.END, '•  ', (bubble_tag, 'bullet'))
                insert_inline(stripped[2:].strip(), 'bullet')
                self.chat_history.insert(tk.END, '\n', (bubble_tag,))
            else:
                insert_inline(stripped, 'body')
                self.chat_history.insert(tk.END, '\n', (bubble_tag,))

    def display_chat_message(self, sender, message):
        """sender: 'user' | 'ai' | 'system' | 'error'"""
        tag_map = {
            'user': ('bubble_user', 'Bạn'),
            'ai': ('bubble_ai', 'AI'),
            'system': ('bubble_system', 'Hệ thống'),
            'error': ('bubble_error', 'Lỗi'),
        }
        bubble_tag, label = tag_map.get(sender, ('bubble_ai', 'AI'))

        self.chat_history.config(state='normal')
        self.chat_history.insert(tk.END, f"{label}\n", (bubble_tag, 'sender_label'))
        if sender == 'ai':
            self._render_markdown_lite(message, bubble_tag)
        else:
            text_tag = {'user': 'body', 'system': 'text_system', 'error': 'text_error'}.get(sender, 'body')
            for line in message.split('\n'):
                self.chat_history.insert(tk.END, line + '\n', (bubble_tag, text_tag))
        self.chat_history.see(tk.END)
        self.chat_history.config(state='disabled')

    # ----- QUẢN LÝ PHIÊN CHAT (SIDEBAR) -----
    def refresh_session_list(self):
        self.session_listbox.delete(0, tk.END)
        self._session_id_order = []
        for s in self.chat_manager.list_sessions_newest_first():
            self.session_listbox.insert(tk.END, s['title'])
            self._session_id_order.append(s['id'])
        if self.active_session_id in self._session_id_order:
            idx = self._session_id_order.index(self.active_session_id)
            self.session_listbox.selection_clear(0, tk.END)
            self.session_listbox.selection_set(idx)

    def on_session_selected(self, event):
        sel = self.session_listbox.curselection()
        if not sel:
            return
        session_id = self._session_id_order[sel[0]]
        self.select_session(session_id)

    def select_session(self, session_id):
        self.active_session_id = session_id
        self.render_session_messages()
        self.refresh_session_list()

    def new_chat_session(self):
        if self.active_session_id:
            active_session = self.chat_manager.get_session(self.active_session_id)
            if active_session and not active_session.get('messages'):
                self.refresh_session_list()
                self.render_session_messages()
                return

        for session in self.chat_manager.sessions:
            if not session.get('messages'):
                self.active_session_id = session['id']
                self.refresh_session_list()
                self.render_session_messages()
                return

        session = self.chat_manager.create_session()
        self.active_session_id = session['id']
        self.refresh_session_list()
        self.render_session_messages()

    def delete_selected_session(self):
        sel = self.session_listbox.curselection()
        if not sel:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn đoạn chat để xóa!")
            return
        session_id = self._session_id_order[sel[0]]
        if not messagebox.askyesno("Xác nhận", "Xóa đoạn chat này?"):
            return
        self.chat_manager.delete_session(session_id)
        if self.active_session_id == session_id:
            self.active_session_id = None
        if self.chat_manager.sessions:
            self.select_session(self.chat_manager.sessions[-1]['id'])
        else:
            self.new_chat_session()

    def render_session_messages(self):
        """Vẽ lại toàn bộ tin nhắn của phiên chat đang chọn."""
        self.chat_history.config(state='normal')
        self.chat_history.delete('1.0', tk.END)
        self.chat_history.config(state='disabled')
        session = self.chat_manager.get_session(self.active_session_id)
        if not session or not session['messages']:
            self.chat_history.config(state='normal')
            self.chat_history.insert(
                tk.END,
                "Chatbot đang trong quá trình phát triển, nếu có sai sót hoặc chưa hợp lý, vui lòng bỏ qua và không quá tin tưởng vào các nhận xét của AI.\n"
                "Nếu Chatbot không hoạt động vui lòng cài đặt Ollama và tải model bằng cách vào cmd và chạy lệnh: \"ollama pull qwen2.5:3b-instruct\"\n",
                ('bubble_system', 'text_system')
            )
            self.chat_history.config(state='disabled')
            return
        for msg in session['messages']:
            if msg.get('Prompt'):
                self.display_chat_message('user', msg['Prompt'])
            if msg.get('Answer'):
                self.display_chat_message('ai', msg['Answer'])

    # ----- GỬI TIN NHẮN / GỌI AI -----
    def send_user_message(self):
        user_text = self.user_input_var.get().strip()
        if not user_text:
            return
        self.user_input_var.set("")
        self.display_chat_message('user', user_text)
        self.send_ai_request(user_text)

    def trigger_analysis(self):
        analysis_prompt = (
            "Hãy phân tích kết quả học tập của tôi: chỉ ra môn mạnh, môn yếu, "
            "xu hướng học tập, và nhận xét thẳng thắn nếu có vấn đề. Gợi ý hướng "
            "học tập và định hướng nghề nghiệp phù hợp."
        )
        self.display_chat_message('user', analysis_prompt)
        self.send_ai_request(analysis_prompt)

    def _start_thinking_indicator(self):
        self._thinking_seconds = 0
        self.chat_status_label.config(text="🤖 AI đang suy nghĩ...")
        self._tick_thinking_indicator()

    def _tick_thinking_indicator(self):
        self._thinking_seconds += 1
        self.chat_status_label.config(text=f"🤖 AI đang suy nghĩ... ({self._thinking_seconds}s)")
        self._thinking_job = self.chat_screen.after(1000, self._tick_thinking_indicator)

    def _stop_thinking_indicator(self):
        if getattr(self, '_thinking_job', None):
            try:
                self.chat_screen.after_cancel(self._thinking_job)
            except Exception:
                pass
            self._thinking_job = None
        self.chat_status_label.config(text="")

    def send_ai_request(self, user_message):
        if not self.active_session_id:
            self.new_chat_session()
        session_id = self.active_session_id

        self._start_thinking_indicator()
        self.chat_screen.update_idletasks()

        # Lấy tối đa 6 lượt hỏi-đáp gần nhất trong phiên để AI nhớ ngữ cảnh
        session = self.chat_manager.get_session(session_id)
        history = []
        if session:
            for msg in session['messages'][-6:]:
                if msg.get('Prompt'):
                    history.append({"role": "user", "content": msg['Prompt']})
                if msg.get('Answer'):
                    history.append({"role": "assistant", "content": msg['Answer']})

        def worker():
            try:
                student_data = self.build_student_data_for_ai()
                system_prompt, full_user_message = self.build_ai_prompt(user_message, student_data)
                ai_response = AIAdvisorService.send_message(system_prompt, full_user_message, history=history)

                def on_success():
                    self.chat_manager.add_message(session_id, user_message, ai_response)
                    if session_id == self.active_session_id:
                        self.display_chat_message('ai', ai_response)
                        self.refresh_session_list()
                    # Sau tin nhắn đầu tiên của phiên, gọi AI sinh title ngắn
                    # gọn dựa trên nội dung trao đổi (chỉ thử một lần/phiên).
                    session_now = self.chat_manager.get_session(session_id)
                    if session_now and not session_now.get('title_attempted') and len(session_now['messages']) == 1:
                        session_now['title_attempted'] = True
                        self.chat_manager.save_sessions()
                        self.generate_session_title(session_id, user_message, ai_response)
                self.chat_screen.after(0, on_success)
            except Exception as e:
                error_text = str(e)

                def on_error():
                    self.chat_manager.add_message(session_id, user_message, f"[Lỗi] {error_text}")
                    if session_id == self.active_session_id:
                        self.display_chat_message('error', error_text)
                        self.refresh_session_list()
                self.chat_screen.after(0, on_error)
            finally:
                self.chat_screen.after(0, self._stop_thinking_indicator)

        threading.Thread(target=worker, daemon=True).start()

    def generate_session_title(self, session_id, user_message, ai_response):
        """Gọi AI (chạy nền, không chặn UI) để đặt tên ngắn gọn cho phiên
        chat dựa trên nội dung trao đổi đầu tiên, thay cho việc chỉ cắt
        chuỗi câu hỏi. Nếu lỗi/timeout thì giữ lại title mặc định hiện có."""
        title_system_prompt = (
            "Bạn có nhiệm vụ đặt tên ngắn gọn cho một đoạn chat, dựa trên nội "
            "dung trao đổi được cung cấp.\n"
            "Yêu cầu:\n"
            "- Tối đa 6 từ, bằng tiếng Việt.\n"
            "- Nêu đúng chủ đề chính của cuộc trò chuyện (ví dụ: 'Phân tích GPA kỳ 1', "
            "'Tư vấn hướng nghề Backend', 'Cách cải thiện môn Toán').\n"
            "- Không dùng dấu ngoặc kép, không có dấu chấm cuối câu, không giải thích gì thêm.\n"
            "- Chỉ trả về duy nhất tên đoạn chat."
        )
        title_user_prompt = (
            f"Câu hỏi của sinh viên: {user_message}\n"
            f"Tóm tắt câu trả lời của AI: {ai_response[:400]}"
        )

        def worker():
            try:
                # num_predict nhỏ -> chỉ sinh vài từ, rất nhanh.
                raw_title = AIAdvisorService.send_message(
                    title_system_prompt, title_user_prompt, history=None, num_predict=20
                )
                title = raw_title.strip().strip('"').strip("'").strip()
                title = title.split('\n')[0].strip()
                if len(title) > 60:
                    title = title[:60] + "…"

                def apply_title():
                    session = self.chat_manager.get_session(session_id)
                    if session and title:
                        session['title'] = title
                        self.chat_manager.save_sessions()
                        self.refresh_session_list()
                if title:
                    self.chat_screen.after(0, apply_title)
            except Exception:
                pass  # Giữ nguyên title mặc định (câu hỏi đầu) nếu AI lỗi/timeout

        threading.Thread(target=worker, daemon=True).start()

    # ===== IMPORT EXCEL =====
    def import_from_excel(self):
        try:
            file_path = filedialog.askopenfilename(
                title="Chọn file Excel",
                filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
            )
            if not file_path:
                return

            import_window = tk.Toplevel(self.root)
            self.apply_app_icon(import_window)
            import_window.title("Chọn Năm Học & Học Kỳ để Import")
            import_window.geometry("320x200")
            import_window.resizable(False, False)
            import_window.configure(bg=self.colors['CARD'])

            C = self.colors
            tk.Label(import_window, text="Năm Học:", bg=C['CARD'], fg=C['TEXT'],
                     font=('Segoe UI', 10)).pack(pady=(16,4))
            year_var = tk.StringVar(value="Tất cả")
            ttk.Combobox(import_window, textvariable=year_var, width=22,
                         values=["Tất cả"] + self.generate_year_values(), state='readonly').pack()

            tk.Label(import_window, text="Học Kỳ:", bg=C['CARD'], fg=C['TEXT'],
                     font=('Segoe UI', 10)).pack(pady=(10,4))
            semester_var = tk.StringVar(value="Tất cả")
            ttk.Combobox(import_window, textvariable=semester_var, width=22,
                         values=["Tất cả", "1", "2", "3"], state='readonly').pack()

            def start_import():
                year_key = None if year_var.get() == "Tất cả" else self.display_to_year(year_var.get())
                semester_key = None if semester_var.get() == "Tất cả" else semester_var.get()
                import_window.destroy()
                self.do_import_excel(file_path, year_key, semester_key)

            ttk.Button(import_window, text="Import", style='Accent.TButton',
                       command=start_import).pack(pady=20)

        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở file: {str(e)}")

    def do_import_excel(self, file_path, year_str, semester_str):
        try:
            if file_path.lower().endswith('.xls'):
                raise ValueError("File .xls không được hỗ trợ. Vui lòng chuyển sang .xlsx trước khi import.")

            workbook = openpyxl.load_workbook(file_path)
            sheet = workbook.active
            imported_courses = []

            header_row = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True), None)
            if not header_row:
                messagebox.showwarning("Cảnh báo", "File Excel trống hoặc không có dữ liệu header.")
                return

            headers = [str(cell).strip().lower() if cell is not None else "" for cell in header_row]
            year_idx = next((i for i, h in enumerate(headers) if "năm học" in h or "nam hoc" in h), None)
            semester_idx = next((i for i, h in enumerate(headers) if "học kỳ" in h or "hoc ky" in h or "học ky" in h), None)
            name_idx = next((i for i, h in enumerate(headers) if ("tên môn" in h or "ten mon" in h or ("mon" in h and "điểm" not in h))) , None)
            credit_idx = next((i for i, h in enumerate(headers) if "tín chỉ" in h or "tin chi" in h or "credit" in h), None)
            score_idx = next((i for i, h in enumerate(headers) if "điểm (10)" in h or "diem (10)" in h or (("điểm" in h or "diem" in h) and "(4)" not in h)), None)

            # Nếu không tìm thấy header rõ ràng, cho fallback theo định dạng Export Excel của app.
            if name_idx is None and len(headers) >= 4:
                name_idx = 3
            if credit_idx is None and len(headers) >= 8:
                credit_idx = 7
            if score_idx is None and len(headers) >= 5:
                score_idx = 4
            if year_idx is None and len(headers) >= 1:
                year_idx = 0
            if semester_idx is None and len(headers) >= 2:
                semester_idx = 1

            if name_idx is None or credit_idx is None or score_idx is None:
                messagebox.showwarning("Cảnh báo", "Không thể xác định cột 'Tên Môn', 'Tín Chỉ' hoặc 'Điểm (10)' trong file Excel.")
                return

            for row_idx, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
                if not row or len(row) <= max(name_idx, credit_idx, score_idx):
                    continue
                try:
                    course_name = str(row[name_idx]).strip() if row[name_idx] else None
                    credits = float(row[credit_idx]) if row[credit_idx] is not None else 0
                    if not course_name or credits <= 0:
                        continue

                    score_10 = None
                    if row[score_idx] is not None:
                        try:
                            score_10 = float(row[score_idx])
                        except (ValueError, TypeError):
                            score_10 = None

                    if score_10 is None or not (0 <= score_10 <= 10):
                        continue

                    course_year = year_str if year_str is not None else self.display_to_year(str(row[year_idx])) if year_idx is not None and year_idx < len(row) and row[year_idx] is not None else self.display_to_year(self.current_year)
                    course_semester = semester_str if semester_str is not None else str(row[semester_idx]).strip() if semester_idx is not None and semester_idx < len(row) and row[semester_idx] is not None else "1"

                    imported_courses.append({
                        'name': course_name,
                        'score_10': score_10,
                        'score_4': self.convert_score_10_to_4(score_10),
                        'credit': credits,
                        'year': course_year,
                        'semester': course_semester
                    })
                except (ValueError, TypeError):
                    continue

            if not imported_courses:
                messagebox.showwarning("Cảnh báo", "Không tìm thấy dữ liệu hợp lệ trong file!")
                return

            display_year = "Từ file" if year_str is None else self.year_to_display(year_str)
            display_semester = "Từ file" if semester_str is None else semester_str
            if messagebox.askyesno("Xác nhận Import",
                                   f"Tìm thấy {len(imported_courses)} môn học.\n"
                                   f"Năm: {display_year}, Kỳ: {display_semester}\n"
                                   "Bạn có muốn thêm vào danh sách?"):
                self.courses.extend(imported_courses)
                self.sort_courses()
                self.update_table()
                messagebox.showinfo("Thành công", f"Đã import {len(imported_courses)} môn học!")

        except ValueError as e:
            messagebox.showerror("Lỗi", str(e))
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc file Excel: {str(e)}")

    # ===== EXPORT EXCEL =====
    def export_to_excel(self):
        if not self.courses:
            messagebox.showwarning("Cảnh báo", "Không có dữ liệu để xuất!")
            return
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                filetypes=[("Excel files", "*.xlsx")],
                title="Lưu file Excel"
            )
            if not file_path:
                return

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "GPA"

            # Style
            hdr_fill = PatternFill("solid", fgColor="252A3D")
            hdr_font = Font(bold=True, color="8B91A8", size=10)
            cell_font = Font(color="E8EAF0", size=10)
            center = Alignment(horizontal='center', vertical='center')
            thin = Border(bottom=Side(style='thin', color="313654"))

            headers = ['Năm Học', 'Học Kỳ', 'STT', 'Tên Môn', 'Điểm (10)', 'Điểm (4)', 'Xếp Loại', 'Tín Chỉ', 'Điểm × Tín']
            col_widths = [16, 10, 6, 35, 12, 12, 12, 10, 12]

            for col_idx, (h, w) in enumerate(zip(headers, col_widths), 1):
                cell = ws.cell(row=1, column=col_idx, value=h)
                cell.font = hdr_font
                cell.fill = hdr_fill
                cell.alignment = center
                cell.border = thin
                ws.column_dimensions[get_column_letter(col_idx)].width = w

            ws.row_dimensions[1].height = 24

            self.sort_courses()
            cur_year = cur_sem = None
            stt = 0
            for r_idx, course in enumerate(self.courses, 2):
                y, s = course['year'], course['semester']
                if y != cur_year or s != cur_sem:
                    cur_year, cur_sem = y, s
                    stt = 0
                stt += 1

                row_data = [
                    self.year_to_display(y),
                    s,
                    stt,
                    course['name'],
                    course['score_10'],
                    course['score_4'],
                    self.GRADE_LETTER.get(course['score_4'], '-'),
                    course['credit'],
                    round(course['score_4'] * course['credit'], 2)
                ]
                fill = PatternFill("solid", fgColor="1E2440" if r_idx % 2 == 0 else "1A1F35")
                for c_idx, val in enumerate(row_data, 1):
                    cell = ws.cell(row=r_idx, column=c_idx, value=val)
                    cell.font = cell_font
                    cell.fill = fill
                    cell.alignment = center if c_idx != 4 else Alignment(horizontal='left', vertical='center')
                    cell.border = thin

            # GPA summary
            last = len(self.courses) + 3
            total_credit = sum(c['credit'] for c in self.courses)
            gpa = sum(c['score_4'] * c['credit'] for c in self.courses) / total_credit if total_credit else 0
            avg10 = sum(c['score_10'] * c['credit'] for c in self.courses) / total_credit if total_credit else 0

            summary_font = Font(bold=True, color="5B8DEE", size=10)
            for r, label, val in [
                (last,   "Tổng Tín Chỉ:", total_credit),
                (last+1, "GPA (hệ 4):",  round(gpa, 2)),
                (last+2, "TB (hệ 10):",  round(avg10, 2)),
                (last+3, "Xếp Loại:",    self.get_classification(gpa)),
            ]:
                ws.cell(row=r, column=3, value=label).font = summary_font
                ws.cell(row=r, column=4, value=val).font   = summary_font

            wb.save(file_path)
            messagebox.showinfo("Thành công", f"Đã xuất Excel:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể xuất Excel: {str(e)}")

    # ===== CONVERT =====
    def convert_score_10_to_4(self, score_10):
        try:
            score = float(score_10)
            for (min_score, max_score), grade_4 in self.GRADE_SCALE.items():
                if min_score <= score <= max_score:
                    return grade_4
        except ValueError:
            return None
        return None

    def sort_courses(self):
        self.courses.sort(key=lambda x: (int(x['year']), int(x['semester'])))

    def get_classification(self, gpa):
        if gpa >= 3.6:
            return "Xuất Sắc"
        elif gpa >= 3.2:
            return "Giỏi"
        elif gpa >= 2.5:
            return "Khá"
        elif gpa >= 2.0:
            return "Trung Bình"
        elif gpa >= 1.0:
            return "Yếu"
        else:
            return "Kém"

    # ===== ADD =====
    def add_course(self):
        try:
            name = self.course_name_var.get().strip()
            score_str = self.score_var.get().strip()
            credit_str = self.credit_var.get().strip()
            year_display = self.year_var.get().strip()
            semester_str = self.semester_var.get().strip()

            if not name or not score_str or not credit_str:
                messagebox.showwarning("Cảnh báo", "Vui lòng nhập đầy đủ thông tin!")
                return

            score = float(score_str)
            credit = float(credit_str)

            if not (0 <= score <= 10):
                messagebox.showerror("Lỗi", "Điểm phải trong khoảng 0-10!")
                return
            if credit <= 0:
                messagebox.showerror("Lỗi", "Tín chỉ phải lớn hơn 0!")
                return

            year_key = self.display_to_year(year_display)

            self.courses.append({
                'name': name,
                'score_10': score,
                'score_4': self.convert_score_10_to_4(score),
                'credit': credit,
                'year': year_key,
                'semester': semester_str
            })
            self.sort_courses()
            self.update_table()
            self.course_name_var.set("")
            self.score_var.set("")
            self.credit_var.set("")

        except ValueError:
            messagebox.showerror("Lỗi", "Vui lòng nhập số hợp lệ!")

    # ===== UPDATE TABLE =====
    def update_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        self.sort_courses()
        self.update_filter_status()
        filtered_courses = self.get_filtered_courses()

        cur_year = cur_sem = None
        stt = 0
        row_count = 0

        for idx, course in filtered_courses:
            y, s = course['year'], course['semester']
            if y != cur_year or s != cur_sem:
                cur_year, cur_sem = y, s
                stt = 0
            stt += 1
            row_count += 1

            grade_letter = self.GRADE_LETTER.get(course['score_4'], "-")
            weighted = course['score_4'] * course['credit']
            tag = 'odd' if row_count % 2 == 1 else 'even'

            self.tree.insert('', 'end', iid=str(idx), tags=(tag,), values=(
                self.year_to_display(y),
                s,
                stt,
                course['name'],
                f"{course['score_10']:.1f}",
                f"{course['score_4']:.1f}",
                grade_letter,
                f"{course['credit']:.1f}",
                f"{weighted:.2f}"
            ))

        self.calculate_gpa([course for _, course in filtered_courses])

    def get_filtered_courses(self):
        year_filter = self.filter_year.get()
        sem_filter = self.filter_semester.get()

        filtered = []
        for idx, course in enumerate(self.courses):
            if year_filter != "Tất cả" and year_filter and self.year_to_display(course['year']) != year_filter:
                continue
            if sem_filter != "Cả năm" and sem_filter and str(course['semester']) != sem_filter:
                continue
            filtered.append((idx, course))
        return filtered

    def update_filter_status(self):
        year_filter = self.filter_year.get()
        sem_filter = self.filter_semester.get()
        if year_filter == "Tất cả" and sem_filter == "Cả năm":
            self.filter_status_var.set("Bộ lọc: Tất cả")
        elif year_filter == "Tất cả":
            self.filter_status_var.set(f"Bộ lọc: Học kỳ {sem_filter}")
        elif sem_filter == "Cả năm":
            self.filter_status_var.set(f"Bộ lọc: Năm học {year_filter}")
        else:
            self.filter_status_var.set(f"Bộ lọc: {year_filter}, Kỳ {sem_filter}")

    def open_filter_overlay(self):
        if self.filter_window and tk.Toplevel.winfo_exists(self.filter_window):
            self.filter_window.lift()
            return

        C = self.colors
        self.filter_window = tk.Toplevel(self.root)
        self.filter_window.title("Bộ lọc môn học")
        self.filter_window.transient(self.root)
        self.filter_window.grab_set()
        self.filter_window.configure(bg=C['CARD'])
        self.filter_window.resizable(False, False)
        self.apply_app_icon(self.filter_window)

        outer = tk.Frame(self.filter_window, bg=C['CARD'], padx=20, pady=16)
        outer.pack(fill=tk.BOTH, expand=True)

        tk.Label(outer, text="Năm học", bg=C['CARD'], fg=C['TEXT'], font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, sticky=tk.W)
        year_values = ["Tất cả"] + self.generate_year_values()
        year_cb = ttk.Combobox(outer, textvariable=self.filter_year, values=year_values,
                               state='readonly', width=30)
        year_cb.grid(row=1, column=0, sticky=tk.W, pady=(4, 14))

        tk.Label(outer, text="Học kỳ", bg=C['CARD'], fg=C['TEXT'], font=('Segoe UI', 10, 'bold')).grid(row=2, column=0, sticky=tk.W)
        semester_cb = ttk.Combobox(outer, textvariable=self.filter_semester,
                                   values=["Cả năm", "1", "2", "3"], state='readonly', width=30)
        semester_cb.grid(row=3, column=0, sticky=tk.W, pady=(4, 14))

        footer = tk.Frame(outer, bg=C['CARD'])
        footer.grid(row=4, column=0, sticky=tk.EW)
        footer.columnconfigure(0, weight=1)
        footer.columnconfigure(1, weight=1)

        ttk.Button(footer, text="Áp dụng", style='Accent.TButton', width=14,
                   command=lambda: [self.update_table(), self.filter_window.destroy()]).grid(row=0, column=0, sticky=tk.EW, padx=(0, 8))
        ttk.Button(footer, text="Xóa bộ lọc", style='Ghost.TButton', width=14,
                   command=self.clear_filter).grid(row=0, column=1, sticky=tk.EW)

        self.filter_window.update_idletasks()
        x = self.root.winfo_x() + (self.root.winfo_width() - self.filter_window.winfo_width()) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - self.filter_window.winfo_height()) // 2
        self.filter_window.geometry(f"{self.filter_window.winfo_width()}x{self.filter_window.winfo_height()}+{x}+{y}")

    def clear_filter(self):
        self.filter_year.set("Tất cả")
        self.filter_semester.set("Cả năm")
        if self.filter_window and tk.Toplevel.winfo_exists(self.filter_window):
            self.filter_window.destroy()
        self.update_table()

    # ===== GPA =====
    def calculate_gpa(self, courses=None):
        courses = self.courses if courses is None else courses
        if not courses:
            self.gpa_label.config(text="0.00")
            self.total_credit_label.config(text="0")
            self.classification_label.config(text="—")
            self.avg_10_label.config(text="0.00")
            return

        total_credit = sum(c['credit'] for c in courses)
        gpa   = sum(c['score_4']  * c['credit'] for c in courses) / total_credit if total_credit else 0
        avg10 = sum(c['score_10'] * c['credit'] for c in courses) / total_credit if total_credit else 0

        self.gpa_label.config(text=f"{gpa:.2f}")
        self.total_credit_label.config(text=f"{total_credit:.0f}")
        self.classification_label.config(text=self.get_classification(gpa))
        self.avg_10_label.config(text=f"{avg10:.2f}")

    # ===== DELETE =====
    def delete_course(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn môn để xóa!")
            return
        item = selected[-1]
        try:
            index = int(item)
        except ValueError:
            index = self.tree.index(item)
        if messagebox.askyesno("Xác nhận", f"Xóa môn '{self.courses[index]['name']}'?"):
            self.courses.pop(index)
            self.update_table()

    # ===== EDIT =====
    def edit_course(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn môn để sửa!")
            return
        item = selected[-1]
        try:
            index = int(item)
        except ValueError:
            index = self.tree.index(item)
        course = self.courses[index]
        C = self.colors

        win = tk.Toplevel(self.root)
        self.apply_app_icon(win)
        win.title("Sửa Thông Tin Môn Học")
        win.resizable(False, False)
        win.configure(bg=C['CARD'])

        fields = [
            ("Tên Môn", course['name']),
            ("Điểm (0-10)", str(course['score_10'])),
            ("Tín Chỉ", str(course['credit'])),
        ]
        entry_vars = []
        entry_style = dict(bg=C['CARD'], fg=C['TEXT'], insertbackground=C['TEXT'],
                           relief='solid', font=('Segoe UI', 10, 'bold'), bd=2,
                           highlightthickness=0)

        for i, (lbl, val) in enumerate(fields):
            tk.Label(win, text=lbl, bg=C['CARD'], fg=C['TEXT_DIM'],
                     font=('Segoe UI', 9)).grid(row=i*2, column=0, sticky=tk.W, padx=16, pady=(12,2))
            var = tk.StringVar(value=val)
            tk.Entry(win, textvariable=var, width=34, **entry_style).grid(row=i*2+1, column=0, sticky=tk.EW, padx=16, ipady=5)
            entry_vars.append(var)

        name_var, score_var, credit_var = entry_vars

        tk.Label(win, text="Năm Học", bg=C['CARD'], fg=C['TEXT_DIM'],
                 font=('Segoe UI', 9)).grid(row=6, column=0, sticky=tk.W, padx=16, pady=(12,2))
        year_var = tk.StringVar(value=self.year_to_display(course['year']))
        ttk.Combobox(win, textvariable=year_var, values=self.generate_year_values(),
                     state='readonly', width=32).grid(row=7, column=0, sticky=tk.EW, padx=16)

        tk.Label(win, text="Học Kỳ", bg=C['CARD'], fg=C['TEXT_DIM'],
                 font=('Segoe UI', 9)).grid(row=8, column=0, sticky=tk.W, padx=16, pady=(10,2))
        semester_var = tk.StringVar(value=course['semester'])
        ttk.Combobox(win, textvariable=semester_var, values=["1","2","3"],
                     state='readonly', width=32).grid(row=9, column=0, sticky=tk.EW, padx=16)

        def save_changes():
            try:
                new_name   = name_var.get().strip()
                new_score  = float(score_var.get())
                new_credit = float(credit_var.get())
                new_year   = self.display_to_year(year_var.get())
                new_sem    = semester_var.get()

                if not new_name:
                    messagebox.showwarning("Cảnh báo", "Tên môn không được để trống!")
                    return
                if not (0 <= new_score <= 10):
                    messagebox.showerror("Lỗi", "Điểm phải trong khoảng 0-10!")
                    return
                if new_credit <= 0:
                    messagebox.showerror("Lỗi", "Tín chỉ phải lớn hơn 0!")
                    return

                self.courses[index].update({
                    'name': new_name, 'score_10': new_score,
                    'score_4': self.convert_score_10_to_4(new_score),
                    'credit': new_credit, 'year': new_year, 'semester': new_sem
                })
                self.sort_courses()
                self.update_table()
                win.destroy()
            except ValueError:
                messagebox.showerror("Lỗi", "Vui lòng nhập số hợp lệ!")

        button_frame = tk.Frame(win, bg=C['CARD'])
        button_frame.grid(row=10, column=0, sticky=tk.EW, padx=16, pady=(12,18))
        button_frame.columnconfigure(0, weight=1)

        ttk.Button(button_frame, text="Lưu Thay Đổi", style='Accent.TButton',
                   command=save_changes).grid(row=0, column=0, sticky=tk.EW)

        win.update_idletasks()
        width = win.winfo_reqwidth()
        height = win.winfo_reqheight()
        x = self.root.winfo_x() + (self.root.winfo_width() - width) // 2
        y = self.root.winfo_y() + (self.root.winfo_height() - height) // 2
        win.geometry(f"{width}x{height}+{x}+{y}")

        win.columnconfigure(0, weight=1)

    # ===== CLEAR ALL =====
    def clear_all(self):
        if not self.courses:
            messagebox.showinfo("Thông báo", "Danh sách trống!")
            return
        if messagebox.askyesno("Xác nhận", "Bạn có chắc muốn xóa tất cả môn học?"):
            self.courses.clear()
            self.update_table()


def main():
    if sys.platform.startswith("win"):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(GPACalculator.APP_ID)
        except Exception:
            pass
    root = tk.Tk()
    app = GPACalculator(root)
    root.mainloop()


if __name__ == "__main__":
    main()