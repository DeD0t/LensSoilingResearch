"""LensSoilingResearch demonstration application: Tk desktop GUI and reproducible CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import traceback

from . import demo7 as d


BG="#edf1f5"
CARD="#ffffff"
INK="#18283b"
MUTED="#52677b"
BLUE="#2359a8"
LINE="#d8e1eb"
DARK="#152c49"


def pct(x, digits=2):
    if x is None or x=="":
        return "—"
    val=float(x)*100
    if val and abs(val)<10**(-digits):
        return f"{val:.3g}%"
    return f"{val:.{digits}f}%"


def pp(x):
    return f"{float(x)*100:+.6f} п.п."


def launch(ctx):
    """Tk is imported only for GUI. CLI/test routes work without display."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    class Application:
        def __init__(self,root):
            self.root=root
            root.title("LensSoilingResearch — сегментация загрязнений объектива")
            sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
            root.geometry(f"{min(1380,sw-40)}x{min(870,sh-85)}")
            root.minsize(min(1060,sw-60),min(690,sh-110))
            root.configure(bg=BG)
            self.style=ttk.Style(root); self.style.theme_use("clam")
            self.style.configure(".",font=("Segoe UI",10),foreground=INK)
            self.style.configure("TFrame",background=BG)
            self.style.configure("Card.TFrame",background=CARD)
            self.style.configure("TLabel",background=BG,foreground=INK)
            self.style.configure("Card.TLabel",background=CARD)
            self.style.configure("Muted.TLabel",background=BG,foreground=MUTED)
            self.style.configure("CardMuted.TLabel",background=CARD,foreground=MUTED)
            self.style.configure("CardTitle.TLabel",background=CARD,foreground=INK,font=("Segoe UI",11,"bold"))
            self.style.configure("TButton",padding=(10,6),background=CARD,bordercolor=LINE)
            self.style.map("TButton",background=[("active","#e1eaf8")])
            self.style.configure("Primary.TButton",padding=(11,9),background=BLUE,foreground="white",bordercolor=BLUE,font=("Segoe UI",10,"bold"))
            self.style.map("Primary.TButton",background=[("active","#184786"),("disabled","#9aaec8")],
                           foreground=[("disabled","#eff4f9")])
            self.style.configure("TNotebook",background=BG,borderwidth=0)
            self.style.configure("TNotebook.Tab",padding=(16,8),font=("Segoe UI",10,"bold"))
            self.style.map("TNotebook.Tab",background=[("selected",CARD)],foreground=[("selected",BLUE)])
            self.style.configure("Treeview",rowheight=25,fieldbackground=CARD,background=CARD,borderwidth=0)
            self.style.configure("Treeview.Heading",background="#e4ebf3",foreground=INK,font=("Segoe UI",9,"bold"))
            self.style.map("Treeview",background=[("selected","#dceafa")],foreground=[("selected",INK)])
            self.style.configure("Horizontal.TProgressbar",troughcolor="#dce4ef",background=BLUE)
            self.messages=queue.Queue();self.worker=None;self.cancel_event=None
            self.closing=False;self.view=None;self.playing=False;self.play_id=None;self.resized=None
            self.source=None;self.kind=None;self.frame_no=1;self.tkimages=[];self.busy=False
            self.status=tk.StringVar(value="Выберите источник для демонстрации.")
            self.source_label=tk.StringVar(value="Источник не выбран")
            self.seed=tk.StringVar(value="42")
            self.device=tk.StringVar(value="cuda" if d.torch.cuda.is_available() else "cpu")
            self.start=tk.StringVar(value="0")
            self.duration=tk.StringVar(value="24")
            self.compare_a=tk.StringVar(value="B0");self.compare_b=tk.StringVar(value="B3")
            self.display=tk.StringVar(value="Наложение")
            self.aux=tk.StringVar(value="Эталон")
            self.timeline=tk.DoubleVar(value=1);self.timeline_label=tk.StringVar(value="Кадр —")
            self.frame_note=tk.StringVar(value="Обработка будет выполняться только после запуска.")
            self.result_label=tk.StringVar(value="Нет завершённого демонстрационного запуска")
            self._header(); self._build_demo(); self._build_research()
            self.root.protocol("WM_DELETE_WINDOW",self.close)
            self.root.after(70,self.poll)
            self.refresh_controls()

        def _header(self):
            head=tk.Frame(self.root,bg=DARK,padx=22,pady=14)
            head.pack(fill="x")
            text=tk.Frame(head,bg=DARK);text.pack(side="left")
            tk.Label(text,text="LensSoilingResearch",font=("Segoe UI",20,"bold"),fg="white",bg=DARK).pack(anchor="w")
            tk.Label(text,text="Сегментация локальных загрязнений объектива",font=("Segoe UI",10),fg="#bcd0ea",bg=DARK).pack(anchor="w")
            tk.Label(head,text="384 × 256   •   5 кадров/с\nЗафиксированные параметры этапа 6",justify="right",
                     font=("Segoe UI",10),fg="#dce9f7",bg=DARK).pack(side="right")
            self.notebook=ttk.Notebook(self.root)
            self.notebook.pack(expand=True,fill="both",padx=12,pady=(10,5))
            status=ttk.Frame(self.root,padding=(14,4,14,9))
            status.pack(fill="x")
            self.progress=ttk.Progressbar(status,mode="determinate",length=180,maximum=100)
            self.progress.pack(side="right",padx=(10,0))
            ttk.Label(status,textvariable=self.status,style="Muted.TLabel",wraplength=1050).pack(side="left",fill="x",expand=True)

        def label(self,parent,text,muted=False,**kw):
            return ttk.Label(parent,text=text,style="CardMuted.TLabel" if muted else "Card.TLabel",**kw)

        def _build_demo(self):
            page=ttk.Frame(self.notebook);self.notebook.add(page,text="  Демонстрация  ")
            page.columnconfigure(1,weight=1);page.rowconfigure(0,weight=1)
            side_host=ttk.Frame(page,style="Card.TFrame")
            side_host.grid(row=0,column=0,sticky="nsw",padx=(0,10),pady=5)
            side_canvas=tk.Canvas(side_host,bg=CARD,highlightthickness=0,width=258)
            scroll=ttk.Scrollbar(side_host,orient="vertical",command=side_canvas.yview)
            scroll.pack(side="right",fill="y");side_canvas.pack(side="left",fill="both",expand=True)
            side_canvas.configure(yscrollcommand=scroll.set)
            side=ttk.Frame(side_canvas,style="Card.TFrame",padding=12)
            side_win=side_canvas.create_window((0,0),window=side,anchor="nw")
            side.bind("<Configure>",lambda e:side_canvas.configure(scrollregion=side_canvas.bbox("all")))
            side_canvas.bind("<Configure>",lambda e:side_canvas.itemconfigure(side_win,width=e.width))
            def wheel(e):
                side_canvas.yview_scroll(-int(e.delta/120) if e.delta else 0,"units")
                return "break"
            side_canvas.bind("<MouseWheel>",wheel);side.bind("<MouseWheel>",wheel)
            side.columnconfigure(0,weight=1)
            ttk.Label(side,text="Источник",style="CardTitle.TLabel").grid(row=0,column=0,sticky="w")
            self.open_photo=ttk.Button(side,text="Открыть фотографию",command=lambda:self.choose("photo"))
            self.open_photo.grid(row=1,column=0,sticky="ew",pady=(8,4))
            self.open_video=ttk.Button(side,text="Открыть видео",command=lambda:self.choose("video"))
            self.open_video.grid(row=2,column=0,sticky="ew",pady=4)
            self.open_val=ttk.Button(side,text="Выбрать из валидации",command=self.choose_validation)
            self.open_val.grid(row=3,column=0,sticky="ew",pady=4)
            ttk.Label(side,textvariable=self.source_label,style="CardMuted.TLabel",wraplength=228,justify="left").grid(row=4,column=0,sticky="ew",pady=(5,12))
            ttk.Separator(side).grid(row=5,column=0,sticky="ew",pady=(0,10))
            ttk.Label(side,text="Параметры запуска",style="CardTitle.TLabel").grid(row=6,column=0,sticky="w")
            params=ttk.Frame(side,style="Card.TFrame");params.grid(row=7,column=0,sticky="ew",pady=8)
            params.columnconfigure(1,weight=1)
            self.label(params,"Seed").grid(row=0,column=0,sticky="w",pady=3)
            self.seed_box=ttk.Combobox(params,textvariable=self.seed,values=("42","43","44"),state="readonly",width=9)
            self.seed_box.grid(row=0,column=1,sticky="ew",padx=(8,0),pady=3)
            self.label(params,"Устройство").grid(row=1,column=0,sticky="w",pady=3)
            self.device_box=ttk.Combobox(params,textvariable=self.device,values=("cuda","cpu"),state="readonly",width=9)
            self.device_box.grid(row=1,column=1,sticky="ew",padx=(8,0),pady=3)
            self.label(params,"Начало, с").grid(row=2,column=0,sticky="w",pady=3)
            self.start_entry=ttk.Entry(params,textvariable=self.start,width=10);self.start_entry.grid(row=2,column=1,sticky="ew",padx=(8,0),pady=3)
            self.label(params,"До, секунд").grid(row=3,column=0,sticky="w",pady=3)
            self.duration_box=ttk.Combobox(params,textvariable=self.duration,values=("4.8","12","24","60"),state="readonly",width=9)
            self.duration_box.grid(row=3,column=1,sticky="ew",padx=(8,0),pady=3)
            self.label(side,"Начало и длительность — только для видео. Один непрерывный фрагмент SDR, до 60 с.",muted=True,wraplength=228).grid(row=8,column=0,sticky="ew",pady=(0,9))
            self.start_button=ttk.Button(side,text="Запустить обработку",style="Primary.TButton",command=self.start_run)
            self.start_button.grid(row=9,column=0,sticky="ew",pady=(5,4))
            self.cancel_button=ttk.Button(side,text="Отменить",command=self.cancel)
            self.cancel_button.grid(row=10,column=0,sticky="ew",pady=4)
            ttk.Separator(side).grid(row=11,column=0,sticky="ew",pady=12)
            ttk.Label(side,text="Результаты",style="CardTitle.TLabel").grid(row=12,column=0,sticky="w")
            self.open_result=ttk.Button(side,text="Открыть папку запуска",command=self.show_folder)
            self.open_result.grid(row=13,column=0,sticky="ew",pady=(8,4))
            self.reopen_result=ttk.Button(side,text="Просмотреть сохранённый",command=self.reopen_run)
            self.reopen_result.grid(row=14,column=0,sticky="ew",pady=4)
            self.export=ttk.Button(side,text="Сохранить рисунок PNG",command=self.export_figure)
            self.export.grid(row=15,column=0,sticky="ew",pady=4)
            ttk.Label(side,textvariable=self.result_label,style="CardMuted.TLabel",wraplength=228).grid(row=16,column=0,sticky="w",pady=(6,10))
            self.label(side,"Красный — предсказание. Зелёный — независимый эталон. Площадь маски не равна точности.",muted=True,wraplength=228).grid(row=17,column=0,sticky="w")
            work=ttk.Frame(page);work.grid(row=0,column=1,sticky="nsew",pady=5)
            work.columnconfigure(0,weight=1);work.rowconfigure(1,weight=1)
            top=ttk.Frame(work,style="Card.TFrame",padding=(12,8));top.grid(row=0,column=0,sticky="ew")
            for c in (1,3,5,7):top.columnconfigure(c,weight=1)
            self.label(top,"Метод A").grid(row=0,column=0,sticky="w")
            self.a_box=ttk.Combobox(top,textvariable=self.compare_a,state="readonly",width=9)
            self.a_box.grid(row=0,column=1,sticky="ew",padx=(6,12))
            self.label(top,"Метод B").grid(row=0,column=2,sticky="w")
            self.b_box=ttk.Combobox(top,textvariable=self.compare_b,state="readonly",width=9)
            self.b_box.grid(row=0,column=3,sticky="ew",padx=(6,12))
            self.label(top,"Вид").grid(row=0,column=4,sticky="w")
            self.view_box=ttk.Combobox(top,textvariable=self.display,values=("Наложение","Маска"),state="readonly",width=12)
            self.view_box.grid(row=0,column=5,sticky="ew",padx=(6,12))
            self.label(top,"Диагностика").grid(row=0,column=6,sticky="w")
            self.aux_box=ttk.Combobox(top,textvariable=self.aux,state="readonly",width=14)
            self.aux_box.grid(row=0,column=7,sticky="ew",padx=(6,0))
            for w in (self.a_box,self.b_box,self.view_box,self.aux_box):
                w.bind("<<ComboboxSelected>>",lambda e:self.render())
            self.panels=ttk.Frame(work);self.panels.grid(row=1,column=0,sticky="nsew",pady=8)
            self.tiles=[]
            for col in range(2):self.panels.columnconfigure(col,weight=1,uniform="panel")
            for row in range(2):self.panels.rowconfigure(row,weight=1,uniform="panel")
            for i,title in enumerate(("Наблюдаемый кадр","Эталон / диагностика","Метод A","Метод B")):
                tile=ttk.Frame(self.panels,style="Card.TFrame",padding=(9,7))
                tile.grid(row=i//2,column=i%2,sticky="nsew",padx=(0 if i%2==0 else 4,4 if i%2==0 else 0),pady=4)
                tile.rowconfigure(1,weight=1);tile.columnconfigure(0,weight=1)
                label=ttk.Label(tile,text=title,style="CardTitle.TLabel",wraplength=430)
                label.grid(row=0,column=0,sticky="w",pady=(0,5))
                canvas=tk.Canvas(tile,bg="#172838",highlightthickness=0,width=160,height=100)
                canvas.grid(row=1,column=0,sticky="nsew")
                canvas.bind("<Configure>",self.on_resize)
                meta=ttk.Label(tile,text="—",style="CardMuted.TLabel",wraplength=470)
                meta.grid(row=2,column=0,sticky="ew",pady=(5,0))
                self.tiles.append((label,canvas,meta))
            nav=ttk.Frame(work,style="Card.TFrame",padding=(12,7));nav.grid(row=2,column=0,sticky="ew")
            self.prev=ttk.Button(nav,text="◀",width=3,command=lambda:self.set_frame(self.frame_no-1));self.prev.pack(side="left")
            self.play=ttk.Button(nav,text="Воспроизвести",command=self.toggle_play);self.play.pack(side="left",padx=5)
            self.next=ttk.Button(nav,text="▶",width=3,command=lambda:self.set_frame(self.frame_no+1));self.next.pack(side="left")
            ttk.Label(nav,textvariable=self.timeline_label,style="CardMuted.TLabel").pack(side="right",padx=(8,0))
            self.scale=ttk.Scale(nav,from_=1,to=24,variable=self.timeline,command=self.slider)
            self.scale.pack(side="left",fill="x",expand=True,padx=12)
            ttk.Label(work,textvariable=self.frame_note,style="Muted.TLabel",wraplength=830).grid(row=3,column=0,sticky="ew",padx=4,pady=(3,6))
            for _,canvas,_ in self.tiles:self.placeholder(canvas,"Выберите источник и запустите обработку")

        def _build_research(self):
            page=ttk.Frame(self.notebook,padding=10)
            self.notebook.add(page,text="  Результаты исследования  ")
            page.columnconfigure(0,weight=1);page.rowconfigure(2,weight=1)
            hdr=ttk.Frame(page,style="Card.TFrame",padding=14);hdr.grid(row=0,column=0,sticky="ew",pady=(0,10))
            ttk.Label(hdr,text="Основной тест — зафиксированный отчёт этапа 6",style="CardTitle.TLabel").pack(anchor="w")
            self.label(hdr,"18 независимых исходных видео · 1296 пар кадр/маска · 3 seed нейросети; NCC рассчитан один раз.",muted=True).pack(anchor="w",pady=(5,0))
            self.label(hdr,"Данные считываются из проверенного CSV. При демонстрации новый тест не выполняется.",muted=True).pack(anchor="w",pady=(3,0))
            controls=ttk.Frame(page);controls.grid(row=1,column=0,sticky="ew",pady=(0,5))
            self.research_window=tk.StringVar(value="Основное окно (13–24)")
            ttk.Label(controls,text="Окно оценки:").pack(side="left")
            box=ttk.Combobox(controls,textvariable=self.research_window,values=("Основное окно (13–24)","Все кадры (1–24)"),width=29,state="readonly")
            box.pack(side="left",padx=8);box.bind("<<ComboboxSelected>>",lambda e:self.fill_research())
            tree=ttk.Treeview(page,columns=("method","threshold","seeds","iou","dice","recall","fpa"),show="headings",height=9)
            for k,label,w in (("method","Метод",300),("threshold","Порог",72),("seeds","Запусков",75),
                              ("iou","IoU",100),("dice","Dice",100),("recall","Полнота",100),("fpa","FPA",100)):
                tree.heading(k,text=label);tree.column(k,width=w,minwidth=56,anchor="w" if k=="method" else "center",stretch=k=="method")
            tree.grid(row=2,column=0,sticky="nsew")
            self.research_tree=tree
            low=ttk.Frame(page,style="Card.TFrame",padding=14);low.grid(row=3,column=0,sticky="ew",pady=(10,0))
            effect=ctx.main["primary_hypothesis"];secondary=ctx.main["secondary_effect"]
            ttk.Label(low,text="Проверка основной гипотезы",style="CardTitle.TLabel").pack(anchor="w")
            self.label(low,f"B3 − B2: {pp(effect['mean_delta'])}; 95% ДИ [{pp(effect['ci95_low'])}; {pp(effect['ci95_high'])}].").pack(anchor="w",pady=(4,0))
            self.label(low,"Нижняя граница не положительна: основная гипотеза не получила подтверждения.",muted=True,wraplength=1000).pack(anchor="w",pady=(3,0))
            self.label(low,f"Вторичный эффект B4 − B1 при пороге 0,5: {pp(secondary['mean_delta'])}.",muted=True).pack(anchor="w",pady=(4,0))
            ttk.Separator(low).pack(fill="x",pady=9)
            ttk.Label(low,text="Дополнительная проверка физических загрязнений",style="CardTitle.TLabel").pack(anchor="w")
            self.label(low,ctx.real_note,muted=True,wraplength=1010).pack(anchor="w",pady=(4,0))
            if ctx.real:
                metric=next(r for r in ctx.real["metrics"] if r["variant"]=="dirty_all")
                self.label(low,f"IoU B0: {pct(metric['iou'],6)}; результат отрицательный. Одна съёмочная сессия; вне обучающего диапазона площадей.",muted=True,wraplength=1010).pack(anchor="w")
            self.fill_research()

        def fill_research(self):
            tree=self.research_tree
            for node in tree.get_children():tree.delete(node)
            w="primary" if self.research_window.get().startswith("Основное") else "all"
            data={r["method"]:r for r in ctx.main_metrics if r["window"]==w}
            for m in d.METHODS:
                if m not in data:continue
                r=data[m]
                tree.insert("", "end", values=(
                m + " — " + d.METHOD_NAMES[m], f"{ctx.thresholds[m]:g}", 1 if m == "NCC" else r["seeds"],
                                                pct(r["iou"]),pct(r["dice"]),pct(r["recall"]),pct(r["fpa"])))

        def choose(self,kind):
            if self.busy:return
            if kind=="photo":types=[("Фотографии","*.jpg *.jpeg *.png"),("Все файлы","*.*")]
            else:types=[("Видео SDR","*.mp4 *.mov *.mkv *.avi *.webm *.m4v"),("Все файлы","*.*")]
            p=filedialog.askopenfilename(parent=self.root,title="Выберите файл",filetypes=types)
            if p:
                self.kind,self.source=kind,p
                self.source_label.set(("Фото: " if kind=="photo" else "Видео: ")+Path(p).name)
                self.status.set("Источник выбран. Запустите обработку.")
                self.refresh_controls()

        def choose_validation(self):
            if self.busy:return
            window=tk.Toplevel(self.root);window.title("Валидационные последовательности");window.transient(self.root);window.grab_set()
            window.geometry("760x530");window.configure(bg=BG)
            ttk.Label(window,text="Валидация: 18 источников, по 24 кадра в последовательности.",padding=12).pack(anchor="w")
            f=ttk.Frame(window,padding=(10,0));f.pack(fill="both",expand=True)
            tree=ttk.Treeview(f,columns=("seq","scene","variant"),show="headings",selectmode="browse")
            for k,title,width in (("seq","Источник / последовательность",365),("scene","Сцена",130),("variant","Вариант",110)):
                tree.heading(k,text=title);tree.column(k,width=width)
            scroll=ttk.Scrollbar(f,orient="vertical",command=tree.yview);tree.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right",fill="y");tree.pack(side="left",fill="both",expand=True)
            for seq,rows in ctx.catalog.items():
                tree.insert("","end",iid=seq,values=(seq,rows[0]["scene"],rows[0]["variant"]))
            def select(*_):
                selection=tree.selection()
                if not selection:return
                self.kind,self.source="validation",selection[0]
                self.source_label.set("Валидация: "+selection[0]);window.destroy()
                self.status.set("Валидационная последовательность выбрана.");self.refresh_controls()
            ttk.Button(window,text="Выбрать последовательность",style="Primary.TButton",command=select).pack(pady=12)
            tree.bind("<Double-1>",select); first=next(iter(ctx.catalog));tree.selection_set(first);tree.see(first)

        def refresh_controls(self):
            for w in (self.open_photo,self.open_video,self.open_val,self.seed_box,self.device_box):
                w.configure(state="disabled" if self.busy else ("readonly" if w in (self.seed_box,self.device_box) else "normal"))
            video = self.kind=="video" and not self.busy
            self.start_entry.configure(state="normal" if video else "disabled")
            self.duration_box.configure(state="readonly" if video else "disabled")
            self.start_button.configure(state="normal" if self.source and not self.busy else "disabled")
            self.cancel_button.configure(state="normal" if self.busy and not self.cancel_event.is_set() else "disabled")
            self.reopen_result.configure(state="normal" if not self.busy and ctx.paths.output.is_dir() else "disabled")
            for w in (self.open_result,self.export):
                w.configure(state="normal" if self.view and not self.busy else "disabled")
            for w in (self.prev,self.next,self.play,self.scale):
                w.configure(state="normal" if self.view and self.view.frames>1 and not self.busy else "disabled")
            for w in (self.a_box,self.b_box,self.view_box,self.aux_box):
                w.configure(state="readonly" if self.view and not self.busy else "disabled")
            if self.view and self.view.manifest["input_kind"]=="photo":
                self.b_box.configure(state="disabled");self.a_box.configure(state="disabled")

        def start_run(self):
            if self.busy or not self.source:return
            try:
                req=d.Request(self.kind,self.source,int(self.seed.get()),self.device.get(),
                              float(self.start.get().replace(",",".")) if self.kind=="video" else 0.,
                              round(float(self.duration.get())*d.FPS) if self.kind=="video" else 120)
                req.validate()
            except Exception as e:
                messagebox.showerror("Некорректные параметры",str(e),parent=self.root);return
            self.stop_play();self.busy=True;self.cancel_event=threading.Event()
            target=d.run_folder(ctx.paths)
            def job():
                try:
                    path=d.process(ctx,req,target,cancel=self.cancel_event,
                                   progress=lambda msg,n,total:self.messages.put(("progress",msg,n,total)))
                    self.messages.put(("done",path))
                except d.Cancelled as e:self.messages.put(("cancelled",str(e)))
                except Exception as e:
                    traceback.print_exc()
                    self.messages.put(("error",str(e)))
            self.worker=threading.Thread(target=job,name="stage7-inference",daemon=False)
            self.status.set("Подготовка...");self.progress.configure(mode="indeterminate");self.progress.start(15)
            self.refresh_controls();self.worker.start()

        def cancel(self):
            if self.busy:
                self.cancel_event.set();self.status.set("Отмена: ожидается завершение текущего действия...");self.refresh_controls()

        def poll(self):
            try:
                while True:
                    event=self.messages.get_nowait();typ=event[0]
                    if typ=="progress":
                        _,message,n,total=event
                        if not self.cancel_event.is_set():self.status.set(message)
                        if total:
                            self.progress.stop();self.progress.configure(mode="determinate",maximum=total,value=n)
                    else:
                        self.busy=False;self.progress.stop();self.progress.configure(mode="determinate",maximum=100,value=100 if typ=="done" else 0)
                        if typ=="done":
                            try:
                                self.view=d.RunView(event[1])
                                self.setup_run()
                                self.status.set("Демонстрационный запуск завершён. Результаты сохранены.")
                            except Exception as e:
                                self.view=None
                                self.status.set("Не удалось открыть сохранённый результат.")
                                if not self.closing:messagebox.showerror("Ошибка результата",str(e),parent=self.root)
                        else:
                            self.status.set(event[1])
                            if typ=="error" and not self.closing:messagebox.showerror("Ошибка обработки",event[1],parent=self.root)
                        self.refresh_controls()
            except queue.Empty:pass
            if self.closing and (self.worker is None or not self.worker.is_alive()):
                self.root.destroy();return
            self.root.after(80,self.poll)

        def setup_run(self):
            info=self.view.manifest["source"]
            self.result_label.set(info.get("sequence_id",info.get("filename",""))+"\n"+self.view.root.name)
            self.frame_no=1;self.scale.configure(from_=1,to=max(2,self.view.frames));self.timeline.set(1)
            self.a_box.configure(values=self.view.methods);self.b_box.configure(values=self.view.methods)
            self.compare_a.set("B0");self.compare_b.set("B3" if "B3" in self.view.methods else "B0")
            options=[]
            if self.view.manifest["has_reference"]:options.append("Эталон")
            if self.view.manifest["input_kind"]!="photo":options.extend(("Карта g","Карта C−S"))
            options.append("Маска B0")
            self.aux_box.configure(values=options);self.aux.set(options[0])
            self.render()

        def placeholder(self,canvas,text):
            canvas.delete("all");w=max(1,canvas.winfo_width());h=max(1,canvas.winfo_height())
            canvas.create_text(w//2,h//2,text=text,fill="#bac9db",font=("Segoe UI",10),width=max(80,w-24),justify="center")

        def set_panel(self,i,title,image,meta):
            label,canvas,text=self.tiles[i];label.configure(text=title);text.configure(text=meta)
            canvas.delete("all")
            if image is None:
                self.placeholder(canvas,"Нет данных для этого режима")
                self.tkimages.append(None);return
            w=max(canvas.winfo_width()-8,1);h=max(canvas.winfo_height()-8,1)
            src=image.copy()
            src.thumbnail((w,h),Image.Resampling.NEAREST if image.mode=="L" else Image.Resampling.BILINEAR)
            # Upscale to fill the panel without changing aspect ratio, with binary pixels nearest.
            if src.width<w and src.height<h:
                scale=min(w/src.width,h/src.height)
                src=src.resize((max(1,int(src.width*scale)),max(1,int(src.height*scale))),
                               Image.Resampling.NEAREST if image.mode=="L" else Image.Resampling.BILINEAR)
            photo=ImageTk.PhotoImage(src)
            self.tkimages.append(photo);canvas.create_image((w+8)//2,(h+8)//2,image=photo,anchor="center")

        def describe(self,n,m):
            row=self.view.records[n,m]
            s=f"Порог {float(row['threshold']):g} · площадь {pct(row['predicted_fraction'])}"
            if row["has_reference"]=="True":
                s+=f" · IoU {pct(row['iou'])}" if row["iou"]!="" else f" · FPA {pct(row['fpa'])}"
            return s

        def render(self):
            if self.resized is not None:
                try:self.root.after_cancel(self.resized)
                except tk.TclError:pass
                self.resized=None
            if not self.view:
                for _,c,_ in self.tiles:self.placeholder(c,"Выберите источник и запустите обработку")
                return
            try:
                n=self.frame_no;view=self.view;diag=view.details[n];old=self.tkimages;self.tkimages=[]
                self.set_panel(0,"Наблюдаемый кадр",view.panel(n,"B0","input"),"RGB · 384 × 256")
                aux=self.aux.get()
                if aux=="Эталон":
                    im=view.panel(n,"B0","reference")
                    self.set_panel(1,"Эталонная маска",im,"Зелёный: независимая разметка валидации")
                elif aux=="Карта g":
                    self.set_panel(1,"Достоверность накопления g",view.diagnostic(n,"g"),
                                   f"Шкала 0 (чёрный) — 1 (белый) · среднее {float(diag['mean_g']):.4f}")
                elif aux=="Карта C−S":
                    self.set_panel(1,"Разность C − S",view.diagnostic(n,"C_minus_S"),
                                   "−1 синий · 0 белый · +1 красный")
                else:
                    self.set_panel(1,"Бинарная маска B0",view.panel(n,"B0","mask"),"Белый — предсказано загрязнение")
                mode="mask" if self.display.get()=="Маска" else "overlay"
                a=self.compare_a.get();b=self.compare_b.get()
                self.set_panel(2,a+" — "+d.METHOD_NAMES[a],view.panel(n,a,mode),self.describe(n,a))
                if view.manifest["input_kind"]=="photo":
                    self.set_panel(3,"Временные методы недоступны",None,"Одиночный снимок не образует историю кадров.")
                else:self.set_panel(3,b+" — "+d.METHOD_NAMES[b],view.panel(n,b,mode),self.describe(n,b))
                self.timeline_label.set(f"Кадр {n}/{view.frames}"+(f" · {(n-1)/d.FPS:.1f} с" if view.frames>1 else ""))
                if view.manifest["input_kind"]=="photo":
                    self.frame_note.set(f"Seed {view.manifest['seed']} · одиночный снимок · нет эталона и временных метрик.")
                else:
                    cut=" · обнаружен резкий гистограммный переход, история сброшена" if diag["cut_reset"]=="True" else ""
                    ref=" · только валидационная демонстрация" if view.manifest["has_reference"] else " · без эталона"
                    self.frame_note.set(f"Seed {view.manifest['seed']} · история {diag['history']}/5 · принятые совмещения {diag['accepted']}{ref}{cut}")
            except Exception as e:
                self.stop_play();self.status.set(f"Ошибка отображения: {e}")

        def on_resize(self,event):
            if self.resized is not None:
                try:self.root.after_cancel(self.resized)
                except tk.TclError:pass
            self.resized=self.root.after(100,self.render)

        def set_frame(self,n):
            if not self.view or self.busy:return
            self.frame_no=max(1,min(self.view.frames,int(n)));self.timeline.set(self.frame_no);self.render()

        def slider(self,value):
            if self.view and not self.busy:
                n=max(1,min(self.view.frames,round(float(value))))
                if n!=self.frame_no:
                    self.frame_no=n;self.render()

        def toggle_play(self):
            if self.playing:self.stop_play();return
            if not self.view or self.view.frames<2 or self.busy:return
            if self.frame_no==self.view.frames:self.set_frame(1)
            self.playing=True;self.play.configure(text="Пауза");self.play_id=self.root.after(200,self.tick)

        def tick(self):
            self.play_id=None
            if not self.playing or self.busy or not self.view:return
            if self.frame_no>=self.view.frames:self.stop_play();return
            self.set_frame(self.frame_no+1);self.play_id=self.root.after(200,self.tick)

        def stop_play(self):
            self.playing=False
            if self.play_id is not None:
                try:self.root.after_cancel(self.play_id)
                except tk.TclError:pass
                self.play_id=None
            self.play.configure(text="Воспроизвести")

        def show_folder(self):
            if not self.view:return
            try:
                if os.name=="nt":os.startfile(str(self.view.root))
                elif sys.platform=="darwin":subprocess.Popen(["open",str(self.view.root)])
                else:subprocess.Popen(["xdg-open",str(self.view.root)])
            except OSError as e:messagebox.showerror("Не удалось открыть папку",str(e),parent=self.root)

        def reopen_run(self):
            if self.busy:return
            path=filedialog.askdirectory(parent=self.root,initialdir=str(ctx.paths.output),title="Папка завершённого запуска")
            if not path:return
            try:
                folder=Path(path).resolve()
                d.require(folder.is_relative_to(ctx.paths.output.resolve()),"Выберите папку в data/stage7/demo_runs")
                new=d.RunView(folder)
                j=new.manifest
                d.require(j["dataset"]==ctx.protocol["dataset"] and
                          j["checkpoint_sha256"]==ctx.protocol["checkpoints"].get(str(j["seed"])),
                          "Сохранённый запуск не соответствует исследованию")
                self.stop_play();self.view=new;self.setup_run();self.status.set("Открыт сохранённый запуск, инференс не выполнялся.")
                self.refresh_controls()
            except Exception as e:messagebox.showerror("Ошибка открытия",str(e),parent=self.root)

        def export_figure(self):
            if not self.view or self.busy:return
            try:
                methods=list(dict.fromkeys((self.compare_a.get(),self.compare_b.get())))
                if self.view.manifest["input_kind"]!="photo":
                    all_methods=messagebox.askyesnocancel("Экспорт рисунка","Да — B0–B4 и NCC. Нет — только выбранные методы A и B.",parent=self.root)
                    if all_methods is None:return
                    if all_methods:methods=list(d.PRIMARY)
                out=self.view.export_figure(self.frame_no,methods)
                self.status.set(f"Рисунок сохранён: {out.name} (figures/)")
            except Exception as e:messagebox.showerror("Ошибка сохранения",str(e),parent=self.root)

        def close(self):
            self.stop_play()
            if self.busy:
                if not messagebox.askyesno("Завершить приложение","Отменить текущую обработку и закрыть окно?",parent=self.root):return
                self.closing=True;self.cancel()
            else:self.root.destroy()

    root=tk.Tk()
    app=Application(root)
    root.mainloop()


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd(),help="Existing LensSoilingResearch root")
    sub=ap.add_subparsers(dest="cmd")
    sub.add_parser("gui",help="Launch desktop app")
    sub.add_parser("check",help="Read-only audit of existing protocol/checkpoint files")
    smoke=sub.add_parser("smoke",help="Process deterministic first opaque validation sequence, demo only")
    run=sub.add_parser("run",help="Process local photo/video or validation sequence without GUI")
    run.add_argument("--kind",choices=("photo","video","validation"),required=True)
    run.add_argument("--source",required=True)
    run.add_argument("--start",type=float,default=0.)
    run.add_argument("--seconds",type=float,default=24.)
    for sp in (smoke,run):
        sp.add_argument("--seed",type=int,choices=(42,43,44),default=42)
        sp.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=ap.parse_args(argv)
    ctx=d.open_context(d.Paths(a.root.resolve()))
    if a.cmd in (None,"gui"):
        launch(ctx);return
    if a.cmd=="check":
        for seed in d.stage5.SEEDS:
            _,rep=d.stage5.verify_seed(ctx.paths.stage4/f"seed{seed}",seed,ctx.index)
            d.require(rep["checkpoint_sha256"]==ctx.protocol["checkpoints"][str(seed)],"Checkpoint differs")
        print(json.dumps(dict(status="passed",mode="demonstration_read_only",validation_sequences=len(ctx.catalog),
                              seeds=list(d.stage5.SEEDS),cuda_available=d.torch.cuda.is_available(),
                              protocol_sha256=d.PROTOCOL_SHA,main_summary_sha256=d.TEST_SUMMARY_SHA,
                              physical_report_loaded=ctx.real is not None,
                              test_pixels_read=False),indent=2,ensure_ascii=False))
        return
    if a.cmd=="smoke":
        seq=next(k for k,v in ctx.catalog.items() if v[0]["variant"]=="opaque")
        request=d.Request("validation",seq,a.seed,a.device)
    elif a.cmd=="run":
        d.require(d.math.isfinite(a.seconds) and .4<=a.seconds<=60,"Duration must be between 0.4 and 60 seconds")
        request=d.Request(a.kind,a.source,a.seed,a.device,a.start,round(a.seconds*d.FPS))
    else:raise ValueError("Unknown command")
    def progress(msg,n,total):
        print(f"{msg}",flush=True)
    out=d.process(ctx,request,progress=progress)
    print(f"Completed demonstration: {out}")
    print(f"Frames: {d.RunView(out).frames}")


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:
        print("Interrupted; incomplete demo output not retained.",file=sys.stderr);sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}",file=sys.stderr);sys.exit(1)
