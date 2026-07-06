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
    APP_NAME = "StudyInsight AI"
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
        self.root.configure(bg="#111827")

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
        self.create_widgets()
        self.update_table()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')

        # Màu chủ đề tối
        BG        = "#111827"
        CARD      = "#1f2937"
        BORDER    = "#374151"
        ACCENT    = "#6366f1"
        TEXT      = "#f9fafb"
        TEXT_DIM  = "#9ca3af"
        SUCCESS   = "#43c78a"
        DANGER    = "#f05c6e"
        WARN      = "#f5a623"

        self.colors = dict(BG=BG, CARD=CARD, BORDER=BORDER, ACCENT=ACCENT,
                           TEXT=TEXT, TEXT_DIM=TEXT_DIM, SUCCESS=SUCCESS,
                           DANGER=DANGER, WARN=WARN)

        # Frame
        style.configure('Dark.TFrame', background=BG)
        style.configure('Card.TFrame', background=CARD)

        # Label
        style.configure('TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 10))
        style.configure('Title.TLabel', background=BG, foreground=TEXT, font=('Segoe UI', 18, 'bold'))
        style.configure('Sub.TLabel', background=BG, foreground=TEXT_DIM, font=('Segoe UI', 9))
        style.configure('Card.TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 10))
        style.configure('CardTitle.TLabel', background=CARD, foreground=TEXT_DIM, font=('Segoe UI', 9))
        style.configure('StatVal.TLabel', background=CARD, foreground=TEXT, font=('Segoe UI', 22, 'bold'))
        style.configure('StatGPA.TLabel', background=CARD, foreground=SUCCESS, font=('Segoe UI', 22, 'bold'))
        style.configure('StatCredit.TLabel', background=CARD, foreground=ACCENT, font=('Segoe UI', 22, 'bold'))
        style.configure('StatClass.TLabel', background=CARD, foreground=WARN, font=('Segoe UI', 20, 'bold'))
        style.configure('StatAvg.TLabel', background=CARD, foreground="#c07efc", font=('Segoe UI', 22, 'bold'))

        # LabelFrame
        style.configure('Card.TLabelframe', background=CARD, foreground=TEXT_DIM, bordercolor=BORDER, relief='flat')
        style.configure('Card.TLabelframe.Label', background=CARD, foreground=TEXT_DIM, font=('Segoe UI', 9, 'bold'))

        # Entry
        style.configure('TEntry', fieldbackground="#2e3450", foreground=TEXT,
                         insertcolor=TEXT, bordercolor=BORDER, relief='flat', font=('Segoe UI', 10))

        # Combobox
        style.configure('TCombobox', fieldbackground="#2e3450", foreground=TEXT,
                         background="#2e3450", arrowcolor=ACCENT, bordercolor=BORDER, font=('Segoe UI', 10))
        style.map('TCombobox', fieldbackground=[('readonly', '#2e3450')],
                  foreground=[('readonly', TEXT)])

        # Button base
        style.configure('TButton', font=('Segoe UI', 10), relief='flat', borderwidth=0)

        # Button variants
        style.configure('Accent.TButton', background=ACCENT, foreground='white', font=('Segoe UI', 10, 'bold'), padding=(12, 6))
        style.map('Accent.TButton', background=[('active', '#4a7de0'), ('pressed', '#3a6dd0')])

        style.configure('Success.TButton', background=SUCCESS, foreground='white', font=('Segoe UI', 10), padding=(10, 5))
        style.map('Success.TButton', background=[('active', '#35b07a')])

        style.configure('Danger.TButton', background=DANGER, foreground='white', font=('Segoe UI', 10), padding=(10, 5))
        style.map('Danger.TButton', background=[('active', '#d94a5c')])

        style.configure('Warn.TButton', background=WARN, foreground='white', font=('Segoe UI', 10), padding=(10, 5))
        style.map('Warn.TButton', background=[('active', '#d4911f')])

        style.configure('Ghost.TButton', background=BORDER, foreground=TEXT, font=('Segoe UI', 10), padding=(10, 5))
        style.map('Ghost.TButton', background=[('active', '#404870')])

        # Treeview
        style.configure('Treeview', background="#1a1f35", foreground=TEXT,
                         fieldbackground="#1a1f35", font=('Segoe UI', 9),
                         rowheight=28, borderwidth=0, relief='flat')
        style.configure('Treeview.Heading', background=CARD, foreground=TEXT_DIM,
                         font=('Segoe UI', 9, 'bold'), borderwidth=0, relief='flat', padding=6)
        style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', 'white')])
        style.map('Treeview.Heading', background=[('active', BORDER)])

        # Scrollbar
        style.configure('TScrollbar', background=CARD, troughcolor=BG, arrowcolor=TEXT_DIM, borderwidth=0)

    def create_widgets(self):
        C = self.colors
        BG = C['BG']
        CARD = C['CARD']        
        
        # ===== MÀN HÌNH CHÍNH (bọc header+body để có thể chuyển sang màn hình Chat AI) =====
        self.main_screen = tk.Frame(self.root, bg=BG)
        self.main_screen.pack(fill=tk.BOTH, expand=True)

        # ===== HEADER =====
        header = tk.Frame(self.main_screen, bg="#0f172a", pady=16)
        header.pack(fill=tk.X)

        tk.Label(header, text="  🎓  StudyInsight AI", bg="#0f172a",
                 fg=C['TEXT'], font=('Segoe UI', 17, 'bold')).pack(side=tk.LEFT, padx=20)
        tk.Label(header, text="Quản lý GPA • Phân tích học lực • Tư vấn bằng AI", bg="#0f172a",
                 fg=C['TEXT_DIM'], font=('Segoe UI', 9)).pack(side=tk.LEFT)

        # ===== BODY =====
        body = tk.Frame(self.main_screen, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # ===== PHẦN NHẬP =====
        input_card = tk.Frame(body, bg=CARD, padx=16, pady=14)
        input_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(input_card, text="NHẬP THÔNG TIN MÔN HỌC", bg=CARD,
                 fg=C['TEXT_DIM'], font=('Segoe UI', 8, 'bold')).grid(row=0, column=0, columnspan=8, sticky=tk.W, pady=(0, 10))

        # Row labels + entries
        labels = ["Tên Môn", "Điểm (0-10)", "Tín Chỉ", "Năm Học", "Học Kỳ"]
        for i, lbl in enumerate(labels):
            tk.Label(input_card, text=lbl, bg=CARD, fg=C['TEXT_DIM'],
                     font=('Segoe UI', 9)).grid(row=1, column=i*2, sticky=tk.W, padx=(0 if i==0 else 10, 4))

        self.course_name_var = tk.StringVar()
        self.score_var = tk.StringVar()
        self.credit_var = tk.StringVar()
        self.year_var = tk.StringVar(value=self.year_to_display(self.current_year))
        self.semester_var = tk.StringVar(value="1")

        entry_style = dict(bg="#2e3450", fg=C['TEXT'], insertbackground=C['TEXT'],
                           relief='flat', font=('Segoe UI', 10), bd=0, highlightthickness=1,
                           highlightcolor=C['ACCENT'], highlightbackground=C['BORDER'])

        tk.Entry(input_card, textvariable=self.course_name_var, width=22, **entry_style).grid(row=2, column=0, sticky=tk.EW, ipady=5)
        tk.Entry(input_card, textvariable=self.score_var, width=10, **entry_style).grid(row=2, column=2, sticky=tk.EW, padx=(10,0), ipady=5)
        tk.Entry(input_card, textvariable=self.credit_var, width=10, **entry_style).grid(row=2, column=4, sticky=tk.EW, padx=(10,0), ipady=5)

        year_cb = ttk.Combobox(input_card, textvariable=self.year_var, width=13,
                               values=self.generate_year_values(), state='readonly')
        year_cb.grid(row=2, column=6, padx=(10, 0), ipady=4)

        sem_cb = ttk.Combobox(input_card, textvariable=self.semester_var, width=8,
                              values=["1", "2", "3"], state='readonly')
        sem_cb.grid(row=2, column=8, padx=(10, 0), ipady=4)

        ttk.Button(input_card, text="＋  Thêm Môn", style='Accent.TButton',
                   command=self.add_course).grid(row=2, column=10, padx=(14, 0))

        input_card.columnconfigure(0, weight=3)
        input_card.columnconfigure(2, weight=1)
        input_card.columnconfigure(4, weight=1)

        # ===== BẢNG DANH SÁCH =====
        table_card = tk.Frame(body, bg=CARD, padx=0, pady=0)
        table_card.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        table_header = tk.Frame(table_card, bg=CARD, padx=14, pady=10)
        table_header.pack(fill=tk.X)
        tk.Label(table_header, text="DANH SÁCH MÔN HỌC", bg=CARD,
                 fg=C['TEXT_DIM'], font=('Segoe UI', 8, 'bold')).pack(side=tk.LEFT)

        # Nút điều khiển
        btn_frame = tk.Frame(table_header, bg=CARD)
        btn_frame.pack(side=tk.RIGHT)
        ttk.Button(btn_frame, text="✏️ Sửa", style='Ghost.TButton', command=self.edit_course).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="🗑 Xóa", style='Danger.TButton', command=self.delete_course).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="🔄 Xóa Tất Cả", style='Warn.TButton', command=self.clear_all).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="📥 Import Excel", style='Ghost.TButton', command=self.import_from_excel).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="📤 Xuất Excel", style='Ghost.TButton', command=self.export_to_excel).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="💾 Lưu", style='Success.TButton', command=self.save_data).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="🤖 Chat với AI", style='Accent.TButton', command=self.show_chat_screen).pack(side=tk.LEFT, padx=3)

        # Treeview
        tree_container = tk.Frame(table_card, bg="#1a1f35")
        tree_container.pack(fill=tk.BOTH, expand=True, padx=1, pady=(0,1))

        columns = ('Năm Học', 'Kỳ', 'STT', 'Tên Môn', 'Điểm (10)', 'Điểm (4)', 'Xếp Loại', 'Tín Chỉ', 'Điểm × Tín')
        self.tree = ttk.Treeview(tree_container, columns=columns, height=12, show='headings')

        widths = [110, 45, 45, 240, 85, 85, 85, 70, 90]
        for col, width in zip(columns, widths):
            self.tree.column(col, width=width, anchor=tk.CENTER, minwidth=40)
            self.tree.heading(col, text=col)
        self.tree.column('Tên Môn', anchor=tk.W)

        # Tag màu xen kẽ
        self.tree.tag_configure('odd', background="#1e2440")
        self.tree.tag_configure('even', background="#1a1f35")

        scrollbar = ttk.Scrollbar(tree_container, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # ===== PHẦN KẾT QUẢ =====
        result_card = tk.Frame(body, bg=CARD, padx=16, pady=14)
        result_card.pack(fill=tk.X)

        tk.Label(result_card, text="KẾT QUẢ GPA", bg=CARD,
                 fg=C['TEXT_DIM'], font=('Segoe UI', 8, 'bold')).grid(row=0, column=0, columnspan=4, sticky=tk.W, pady=(0,10))

        stat_defs = [
            ("Tổng Tín Chỉ", "0", 'StatCredit.TLabel'),
            ("Điểm GPA (hệ 4)", "0.00", 'StatGPA.TLabel'),
            ("Điểm TB (hệ 10)", "0.00", 'StatAvg.TLabel'),
            ("Xếp Loại", "—", 'StatClass.TLabel'),
        ]

        self.stat_labels = []
        for i, (title, default, style_name) in enumerate(stat_defs):
            box = tk.Frame(result_card, bg="#1e2440", padx=20, pady=12)
            box.grid(row=1, column=i, sticky=tk.EW, padx=6)
            tk.Label(box, text=title, bg="#1e2440", fg=C['TEXT_DIM'],
                     font=('Segoe UI', 9)).pack()
            lbl = ttk.Label(box, text=default, style=style_name)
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
            "- Thẳng thắn, trung thực, KHÔNG tâng bốc, không khen quá mức thực tế.\n"
            "- Nếu điểm thấp, môn yếu, tín chỉ mất cân đối, hoặc học lực đi xuống, "
            "phải nói rõ ràng, không né tránh hay giảm nhẹ vấn đề.\n"
            "- Không dùng câu khen sáo rỗng kiểu 'bạn đang làm rất tốt' nếu dữ liệu "
            "không thật sự cho thấy điều đó.\n"
            "\n"
            "Quy tắc khác:\n"
            "- Luôn trả lời bằng tiếng Việt, ngắn gọn, rõ ràng, đi thẳng vào trọng tâm.\n"
            "- Không nói chung chung, không bịa dữ liệu ngoài dữ liệu được cung cấp.\n"
            "- Nếu dữ liệu chưa đủ thì nói rõ.\n"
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

        # ===== TOP BAR =====
        topbar = tk.Frame(self.chat_screen, bg="#151929", pady=10)
        topbar.pack(fill=tk.X)
        ttk.Button(topbar, text="←  Quay lại", style='Ghost.TButton',
                   command=self.show_main_screen).pack(side=tk.LEFT, padx=(16, 10))
        tk.Label(topbar, text="🤖  AI Advisor", bg="#151929", fg=C['TEXT'],
                 font=('Segoe UI', 13, 'bold')).pack(side=tk.LEFT)
        tk.Label(topbar, text="Cố vấn học tập dựa trên dữ liệu điểm của bạn", bg="#151929",
                 fg=C['TEXT_DIM'], font=('Segoe UI', 9)).pack(side=tk.LEFT, padx=(10, 0))

        # ===== NỘI DUNG: sidebar + khung chat =====
        content = tk.Frame(self.chat_screen, bg=C['BG'])
        content.pack(fill=tk.BOTH, expand=True)

        # ---- Sidebar: danh sách phiên chat ----
        sidebar = tk.Frame(content, bg=C['CARD'], width=230)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        ttk.Button(sidebar, text="＋  Đoạn chat mới", style='Accent.TButton',
                   command=self.new_chat_session).pack(fill=tk.X, padx=10, pady=(12, 8))

        tk.Label(sidebar, text="LỊCH SỬ CHAT (tối đa 20)", bg=C['CARD'], fg=C['TEXT_DIM'],
                 font=('Segoe UI', 8, 'bold')).pack(anchor=tk.W, padx=12, pady=(4, 4))

        list_container = tk.Frame(sidebar, bg=C['CARD'])
        list_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        self.session_listbox = tk.Listbox(list_container, bg="#1a1f35", fg=C['TEXT'],
                                           selectbackground=C['ACCENT'], selectforeground='white',
                                           relief='flat', highlightthickness=0, font=('Segoe UI', 9),
                                           activestyle='none', borderwidth=0)
        self.session_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scroll = ttk.Scrollbar(list_container, orient=tk.VERTICAL, command=self.session_listbox.yview)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.session_listbox.configure(yscrollcommand=list_scroll.set)
        self.session_listbox.bind('<<ListboxSelect>>', self.on_session_selected)

        ttk.Button(sidebar, text="🗑  Xóa đoạn chat", style='Danger.TButton',
                   command=self.delete_selected_session).pack(fill=tk.X, padx=10, pady=(0, 12))

        # ---- Khung chat chính ----
        chat_pane = tk.Frame(content, bg=C['BG'])
        chat_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        chat_top = tk.Frame(chat_pane, bg=C['BG'])
        chat_top.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 6))

        self.chat_history = scrolledtext.ScrolledText(chat_top, wrap=tk.WORD, bg="#1a1f28",
                                                       fg=C['TEXT'], font=('Segoe UI', 10), state='disabled',
                                                       borderwidth=0, highlightthickness=0, padx=10, pady=8)
        self.chat_history.pack(fill=tk.BOTH, expand=True)
        self._setup_chat_tags()

        bottom_frame = tk.Frame(chat_pane, bg=C['BG'])
        bottom_frame.pack(fill=tk.X, padx=12, pady=8)

        self.user_input_var = tk.StringVar()
        self.user_input_entry = tk.Entry(bottom_frame, textvariable=self.user_input_var,
                                         bg="#2e3450", fg=C['TEXT'], insertbackground=C['TEXT'],
                                         relief='flat', font=('Segoe UI', 10))
        self.user_input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.user_input_entry.bind('<Return>', lambda event: self.send_user_message())

        ttk.Button(bottom_frame, text="Gửi", style='Accent.TButton',
                   command=self.send_user_message).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(bottom_frame, text="📊 Phân tích học lực", style='Ghost.TButton',
                   command=self.trigger_analysis).pack(side=tk.LEFT)

        self.chat_status_label = tk.Label(chat_pane, text="", bg=C['BG'], fg=C['TEXT_DIM'], font=('Segoe UI', 9))
        self.chat_status_label.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.chat_screen_built = True

    def _setup_chat_tags(self):
        """Cấu hình tag cho khung chat: mỗi tin nhắn hiển thị dạng 'bong bóng'
        (bubble) giống ChatGPT/Claude - tin của bạn lệch phải, tin AI lệch trái."""
        base_font = ('Segoe UI', 10)
        C = self.colors
        # Bubble nền + lề để tạo cảm giác lệch trái/phải
        self.chat_history.tag_configure('bubble_user', background="#2b3a55",
                                         lmargin1=110, lmargin2=110, rmargin=8,
                                         spacing1=6, spacing3=10, justify='right')
        self.chat_history.tag_configure('bubble_ai', background="#252a3d",
                                         lmargin1=8, lmargin2=8, rmargin=110,
                                         spacing1=6, spacing3=10, justify='left')
        self.chat_history.tag_configure('bubble_system', background="#20243a",
                                         lmargin1=40, lmargin2=40, rmargin=40,
                                         spacing1=4, spacing3=8, justify='center')
        self.chat_history.tag_configure('bubble_error', background="#3a2030",
                                         lmargin1=8, lmargin2=8, rmargin=8,
                                         spacing1=6, spacing3=10, justify='left')
        # Font / màu chữ
        self.chat_history.tag_configure('sender_label', font=('Segoe UI', 8, 'bold'), foreground=C['TEXT_DIM'])
        self.chat_history.tag_configure('body', font=base_font, foreground=C['TEXT'])
        self.chat_history.tag_configure('text_system', font=('Segoe UI', 9, 'italic'), foreground=C['TEXT_DIM'])
        self.chat_history.tag_configure('text_error', font=base_font, foreground='#ffb3bd')
        self.chat_history.tag_configure('bold', font=('Segoe UI', 10, 'bold'))
        self.chat_history.tag_configure('header', font=('Segoe UI', 11, 'bold'), foreground='#ffd479',
                                         spacing1=4, spacing3=2)
        self.chat_history.tag_configure('bullet', spacing1=1, spacing3=1)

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
        self.chat_history.insert(tk.END, '\n')  # khoảng cách giữa các bubble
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
                "Hỏi tôi bất cứ điều gì về kết quả học tập của bạn, hoặc bấm "
                "'📊 Phân tích học lực' để AI đánh giá tổng quan.\n",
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
            year_var = tk.StringVar(value=self.year_to_display(self.current_year))
            ttk.Combobox(import_window, textvariable=year_var, width=22,
                         values=self.generate_year_values(), state='readonly').pack()

            tk.Label(import_window, text="Học Kỳ:", bg=C['CARD'], fg=C['TEXT'],
                     font=('Segoe UI', 10)).pack(pady=(10,4))
            semester_var = tk.StringVar(value="1")
            ttk.Combobox(import_window, textvariable=semester_var, width=22,
                         values=["1", "2", "3"], state='readonly').pack()

            def start_import():
                year_key = self.display_to_year(year_var.get())
                import_window.destroy()
                self.do_import_excel(file_path, year_key, semester_var.get())

            ttk.Button(import_window, text="Import", style='Accent.TButton',
                       command=start_import).pack(pady=20)

        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể mở file: {str(e)}")

    def do_import_excel(self, file_path, year_str, semester_str):
        try:
            workbook = openpyxl.load_workbook(file_path)
            sheet = workbook.active
            imported_courses = []

            for row_idx, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
                if len(row) < 4:
                    continue
                try:
                    course_name = str(row[2]).strip() if row[2] else None
                    credits = float(row[3]) if row[3] else 0
                    if not course_name or credits == 0:
                        continue
                    score_10 = None
                    for cell_idx in range(len(row) - 1, 3, -1):
                        cell_value = row[cell_idx]
                        if cell_value is not None:
                            try:
                                val = float(cell_value)
                                if 0 <= val <= 10:
                                    score_10 = val
                                    break
                            except (ValueError, TypeError):
                                continue
                    if score_10 is None:
                        continue
                    imported_courses.append({
                        'name': course_name,
                        'score_10': score_10,
                        'score_4': self.convert_score_10_to_4(score_10),
                        'credit': credits,
                        'year': year_str,
                        'semester': semester_str
                    })
                except (ValueError, TypeError):
                    continue

            if not imported_courses:
                messagebox.showwarning("Cảnh báo", "Không tìm thấy dữ liệu hợp lệ trong file!")
                return

            display_year = self.year_to_display(year_str)
            if messagebox.askyesno("Xác nhận Import",
                                   f"Tìm thấy {len(imported_courses)} môn học.\n"
                                   f"Năm: {display_year}, Kỳ: {semester_str}\n"
                                   "Bạn có muốn thêm vào danh sách?"):
                self.courses.extend(imported_courses)
                self.sort_courses()
                self.update_table()
                messagebox.showinfo("Thành công", f"Đã import {len(imported_courses)} môn học!")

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
        cur_year = cur_sem = None
        stt = 0
        row_count = 0

        for course in self.courses:
            y, s = course['year'], course['semester']
            if y != cur_year or s != cur_sem:
                cur_year, cur_sem = y, s
                stt = 0
            stt += 1
            row_count += 1

            grade_letter = self.GRADE_LETTER.get(course['score_4'], "-")
            weighted = course['score_4'] * course['credit']
            tag = 'odd' if row_count % 2 == 1 else 'even'

            self.tree.insert('', 'end', tags=(tag,), values=(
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

        self.calculate_gpa()

    # ===== GPA =====
    def calculate_gpa(self):
        if not self.courses:
            self.gpa_label.config(text="0.00")
            self.total_credit_label.config(text="0")
            self.classification_label.config(text="—")
            self.avg_10_label.config(text="0.00")
            return

        total_credit = sum(c['credit'] for c in self.courses)
        gpa   = sum(c['score_4']  * c['credit'] for c in self.courses) / total_credit if total_credit else 0
        avg10 = sum(c['score_10'] * c['credit'] for c in self.courses) / total_credit if total_credit else 0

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
        entry_style = dict(bg="#2e3450", fg=C['TEXT'], insertbackground=C['TEXT'],
                           relief='flat', font=('Segoe UI', 10), bd=0,
                           highlightthickness=1, highlightcolor=C['ACCENT'],
                           highlightbackground=C['BORDER'])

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