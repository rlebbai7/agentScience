import tkinter as tk
from tkinter import ttk, scrolledtext
from agent import PhysicsPaperAgent

class AgentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Physics ArXiv Agent Explorer")
        self.agent = PhysicsPaperAgent()
        self.mode = tk.StringVar(value="qa")

        # Mode selection
        mode_frame = ttk.LabelFrame(root, text="Mode")
        mode_frame.pack(fill="x", padx=5, pady=5)
        for text, value in [
            ("Question & Answer", "qa"),
            ("Area Overview", "overview"),
            ("Future Research Recommendations", "recommend")
        ]:
            ttk.Radiobutton(mode_frame, text=text, variable=self.mode, value=value).pack(side="left", padx=7)

        # Query input
        input_frame = ttk.Frame(root)
        input_frame.pack(fill="x", padx=5, pady=5)
        ttk.Label(input_frame, text="Enter query or topic:").pack(anchor="w")
        self.query_entry = ttk.Entry(input_frame, width=80)
        self.query_entry.pack(fill="x", pady=2)
        self.query_entry.bind("<Return>", lambda e: self.run_agent())
        # Run button
        self.ask_button = ttk.Button(input_frame, text="Run", command=self.run_agent)
        self.ask_button.pack(anchor="e", pady=(3,0))
        # Output
        out_frame = ttk.LabelFrame(root, text="Agent Output")
        out_frame.pack(fill="both", expand=True, padx=5, pady=5)
        self.out_box = scrolledtext.ScrolledText(out_frame, height=20, wrap="word", font=("Consolas", 10))
        self.out_box.pack(fill="both", expand=True)

    def run_agent(self):
        query = self.query_entry.get().strip()
        if not query:
            self.display("Please enter a query or topic.")
            return
        self.out_box.delete("1.0", tk.END)
        self.out_box.insert(tk.END, "Working...\n")
        self.root.update_idletasks()
        try:
            if self.mode.get() == "qa":
                result = self.agent.answer_question(query)
                txt = f"Q: {result['question']}\n\nA: {result['answer']}\n\nSources:\n"
                for src in result['sources']:
                    txt += f" - {src['title']} ({src['date']}): {src['url']}\n"
            elif self.mode.get() == "overview":
                result = self.agent.research_overview(query)
                txt = f"Topic: {result['topic']}\n\nSummary:\n{result['summary']}\n\nYearly Trend: "
                txt += ", ".join(f"{y['year']} ({y['count']})" for y in result['timeline']) + "\n\nTop Papers:\n"
                for p in result['top_papers']:
                    txt += f" - {p['title']} ({p['date']}): {p['url']}\n"
            else:
                result = self.agent.recommend_future_research(query)
                txt = f"Recommendations for: {result['topic']}\n\nFuture Research Ideas:\n"
                for idea in result.get('ideas', []):
                    txt += f" - {idea}\n"
                txt += f"\nRationale:\n{result.get('rationale','')}\n\nReferences:\n"
                for ref in result.get('references', []):
                    txt += f" - {ref['title']} ({ref['date']}): {ref['url']}\n"
            self.display(txt)
        except Exception as e:
            self.display(f"Error: {e}")

    def display(self, msg):
        self.out_box.delete("1.0", tk.END)
        self.out_box.insert(tk.END, msg)

def main():
    root = tk.Tk()
    app = AgentGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
