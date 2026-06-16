import numpy as np
import random
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import time
import sys

# --- Advanced PSO Logic ---
class FullMarkTaskPSO:
    def __init__(self,
                n_tasks,
                n_machines,
                task_loads,
                n_particles=50,
                iterations=150,
                memory_limit=100,
                cpu_min=80,
                cpu_max=150,
                energy_min=1.0,
                energy_max=4.0,
                deadline_min=40,
                deadline_max=100,
                priority_min=1,
                priority_max=6):

        self.n_tasks = n_tasks
        self.n_machines = n_machines
        self.task_loads = np.array(task_loads)
        self.iterations = iterations
        self.n_particles = n_particles

        np.random.seed(42)
        self.m_speeds = np.random.uniform(0.7, 1.3, size=n_machines)
        self.m_memory_limit = memory_limit
        self.cpu_capacity = np.random.randint(cpu_min, cpu_max, size=n_machines)
        self.energy_rate = np.random.uniform(energy_min, energy_max, size=n_machines)
        self.task_deadlines = np.random.randint(deadline_min, deadline_max, size=n_tasks)
        self.task_priorities = np.random.randint(priority_min, priority_max, size=n_tasks)

        self.w, self.c1, self.c2 = 0.8, 2.0, 2.0

        self.particles = np.random.uniform(0, n_machines - 1, (n_particles, n_tasks))
        self.velocities = np.zeros((n_particles, n_tasks))

        self.p_best = np.copy(self.particles)
        self.p_best_scores = np.array([self.evaluate(p) for p in self.particles])
        self.g_best = self.p_best[np.argmin(self.p_best_scores)]
        self.g_best_score = np.min(self.p_best_scores)
        self.history = []
        self.execution_time = 0

    def evaluate(self, position):
        assignment = np.round(position).astype(int)
        assignment = np.clip(assignment, 0, self.n_machines - 1)

        machine_times = np.zeros(self.n_machines)
        machine_mem = np.zeros(self.n_machines)
        machine_cpu = np.zeros(self.n_machines)
        machine_energy = np.zeros(self.n_machines)

        penalty = 0

        for t_idx, m_idx in enumerate(assignment):
            processing_time = self.task_loads[t_idx] * self.m_speeds[m_idx]
            machine_times[m_idx] += processing_time
            machine_mem[m_idx] += 10
            machine_cpu[m_idx] += self.task_loads[t_idx]
            machine_energy[m_idx] += self.task_loads[t_idx] * self.energy_rate[m_idx]

            # Deadline Penalty
            if processing_time > self.task_deadlines[t_idx]:
                penalty += (processing_time - self.task_deadlines[t_idx]) * self.task_priorities[t_idx] * 100

        makespan = np.max(machine_times)

        # Resource Constraints Penalties
        for m in machine_mem:
            if m > self.m_memory_limit:
                penalty += (m - self.m_memory_limit) * 100

        for i in range(self.n_machines):
            if machine_cpu[i] > self.cpu_capacity[i]:
                penalty += (machine_cpu[i] - self.cpu_capacity[i]) * 100

        total_energy = np.sum(machine_energy)
        return makespan + penalty + (0.1 * total_energy)

    def solve(self):
        start = time.time()
        for _ in range(self.iterations):
            for i in range(self.n_particles):
                r1, r2 = random.random(), random.random()
                self.velocities[i] = (self.w * self.velocities[i] +
                                     self.c1 * r1 * (self.p_best[i] - self.particles[i]) +
                                     self.c2 * r2 * (self.g_best - self.particles[i]))

                self.particles[i] = np.clip(self.particles[i] + self.velocities[i], 0, self.n_machines - 1)

                score = self.evaluate(self.particles[i])
                if score < self.p_best_scores[i]:
                    self.p_best_scores[i] = score
                    self.p_best[i] = np.copy(self.particles[i])
                    if score < self.g_best_score:
                        self.g_best_score = score
                        self.g_best = np.copy(self.particles[i])
            self.history.append(self.g_best_score)
        self.execution_time = time.time() - start
        return np.round(self.g_best).astype(int), self.g_best_score

    def complexity_analysis(self):
        return self.iterations * self.n_particles * self.n_tasks

# --- Professional GUI Section ---
class PSO_App:
    def __init__(self, root):
        self.root = root
        self.root.title("Professional Resource Optimizer (Advanced PSO)")
        self.root.geometry("1200x900")
        self.root.configure(bg="#eceff1")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        header = tk.Label(root, text="Task-Machine Assignment Optimizer", font=("Arial", 18, "bold"), bg="#263238", fg="white", pady=10)
        header.pack(fill="x")

        # Container for inputs
        main_input_frame = ttk.LabelFrame(root, text=" Model Parameters & Constraints ")
        main_input_frame.pack(pady=10, padx=30, fill="x")

        # Column 0 Labels and Column 1 Entries
        ttk.Label(main_input_frame, text="Task Workloads (CSV):").grid(row=0, column=0, padx=10, pady=5, sticky="w")
        self.tasks_entry = ttk.Entry(main_input_frame, width=80)
        self.tasks_entry.insert(0, "20, 45, 12, 60, 33, 18, 50, 25, 40, 15, 10")
        self.tasks_entry.grid(row=0, column=1, columnspan=3, padx=10, pady=5)

        ttk.Label(main_input_frame, text="Machine Count:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.machines_entry = ttk.Entry(main_input_frame)
        self.machines_entry.insert(0, "5")
        self.machines_entry.grid(row=1, column=1, padx=10, pady=5, sticky="w")

        ttk.Label(main_input_frame, text="Memory Limit:").grid(row=1, column=2, padx=10, pady=5, sticky="w")
        self.mem_entry = ttk.Entry(main_input_frame)
        self.mem_entry.insert(0, "100")
        self.mem_entry.grid(row=1, column=3, padx=10, pady=5, sticky="w")

        ttk.Label(main_input_frame, text="CPU Min/Max:").grid(row=2, column=0, padx=10, pady=5, sticky="w")
        self.cpu_min = ttk.Entry(main_input_frame, width=10)
        self.cpu_min.insert(0, "80")
        self.cpu_min.grid(row=2, column=1, padx=10, pady=5, sticky="w")
        self.cpu_max = ttk.Entry(main_input_frame, width=10)
        self.cpu_max.insert(0, "150")
        self.cpu_max.grid(row=2, column=1, padx=100, pady=5, sticky="w")

        ttk.Label(main_input_frame, text="Energy Min/Max:").grid(row=2, column=2, padx=10, pady=5, sticky="w")
        self.energy_min = ttk.Entry(main_input_frame, width=10)
        self.energy_min.insert(0, "1.0")
        self.energy_min.grid(row=2, column=3, padx=10, pady=5, sticky="w")
        self.energy_max = ttk.Entry(main_input_frame, width=10)
        self.energy_max.insert(0, "4.0")
        self.energy_max.grid(row=2, column=3, padx=100, pady=5, sticky="w")

        ttk.Label(main_input_frame, text="Deadline Min/Max:").grid(row=3, column=0, padx=10, pady=5, sticky="w")
        self.deadline_min = ttk.Entry(main_input_frame, width=10)
        self.deadline_min.insert(0, "40")
        self.deadline_min.grid(row=3, column=1, padx=10, pady=5, sticky="w")
        self.deadline_max = ttk.Entry(main_input_frame, width=10)
        self.deadline_max.insert(0, "100")
        self.deadline_max.grid(row=3, column=1, padx=100, pady=5, sticky="w")

        ttk.Label(main_input_frame, text="Priority Min/Max:").grid(row=3, column=2, padx=10, pady=5, sticky="w")
        self.priority_min = ttk.Entry(main_input_frame, width=10)
        self.priority_min.insert(0, "1")
        self.priority_min.grid(row=3, column=3, padx=10, pady=5, sticky="w")
        self.priority_max = ttk.Entry(main_input_frame, width=10)
        self.priority_max.insert(0, "6")
        self.priority_max.grid(row=3, column=3, padx=100, pady=5, sticky="w")

        self.run_btn = ttk.Button(main_input_frame, text="Execute Optimization", command=self.execute)
        self.run_btn.grid(row=4, column=3, pady=10, sticky="e", padx=10)

        # Setup Plotting
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(12, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=30, pady=10)

    def execute(self):
        try:
            task_list = [float(x.strip()) for x in self.tasks_entry.get().split(",")]
            machine_count = int(self.machines_entry.get())

            solver = FullMarkTaskPSO(
                n_tasks=len(task_list),
                n_machines=machine_count,
                task_loads=task_list,
                memory_limit=int(self.mem_entry.get()),
                cpu_min=int(self.cpu_min.get()),
                cpu_max=int(self.cpu_max.get()),
                energy_min=float(self.energy_min.get()),
                energy_max=float(self.energy_max.get()),
                deadline_min=int(self.deadline_min.get()),
                deadline_max=int(self.deadline_max.get()),
                priority_min=int(self.priority_min.get()),
                priority_max=int(self.priority_max.get())
            )
            
            best_plan, final_score = solver.solve()

            # Update Convergence Graph
            self.ax1.clear()
            self.ax1.plot(solver.history, color='#e67e22', linewidth=2.5)
            self.ax1.set_title("Algorithm Convergence")
            self.ax1.set_xlabel("Iteration")
            self.ax1.set_ylabel("Fitness Score")
            self.ax1.grid(True, alpha=0.3)

            # Update Resource Graph
            self.ax2.clear()
            loads = np.zeros(machine_count)
            for t_idx, m_idx in enumerate(best_plan):
                loads[m_idx] += task_list[t_idx] * solver.m_speeds[m_idx]
            
            colors = plt.cm.viridis(np.linspace(0, 1, machine_count))
            self.ax2.bar([f"M {i+1}" for i in range(machine_count)], loads, color=colors)
            self.ax2.axhline(y=np.max(loads), color='red', linestyle='--', label=f"Makespan: {np.max(loads):.2f}")
            self.ax2.set_title("Final Resource Utilization")
            self.ax2.legend()

            self.fig.tight_layout()
            self.canvas.draw()
            
            messagebox.showinfo("Optimization Result", 
                                f"Global Best Score: {final_score:.2f}\n"
                                f"Complexity: {solver.complexity_analysis()} ops\n"
                                f"Execution Time: {solver.execution_time:.4f}s")

        except Exception as e:
            messagebox.showerror("Error", f"Input Analysis Failed: {str(e)}")

    def on_closing(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            plt.close('all')
            self.root.quit()
            self.root.destroy()
            sys.exit()

if __name__ == "__main__":
    root = tk.Tk()
    app = PSO_App(root)
    root.mainloop()