import os
import logging
import threading
import subprocess
import json
from collections import defaultdict

# 确保logging配置正确
logging.basicConfig(level=logging.INFO)

class CoverageController:
    def __init__(self, torch_output_dir):
        self.torch_output_dir = torch_output_dir
        self.coverage_data = defaultdict(lambda: {"executed": 0, "total": 0})
        self.lock = threading.Lock()

    def update_coverage(self, file_path, executed, total):
        with self.lock:
            self.coverage_data[file_path]["executed"] += executed
            self.coverage_data[file_path]["total"] += total

    def generate_report(self):
        report = []
        total_executed = 0
        total_possible = 0
        for file_path, data in self.coverage_data.items():
            executed = data["executed"]
            total = data["total"]
            coverage_percentage = (executed / total) * 100 if total > 0 else 0
            report.append(f"{file_path}: {executed}/{total} lines executed ({coverage_percentage:.2f}%)")
            total_executed += executed
            total_possible += total
        overall_coverage = (total_executed / total_possible) * 100 if total_possible > 0 else 0
        report.append(f"Overall coverage: {total_executed}/{total_possible} lines executed ({overall_coverage:.2f}%)")
        return "\n".join(report)

    def save_report(self, report):
        report_path = os.path.join(self.torch_output_dir, "coverage_report.txt")
        with open(report_path, "w") as f:
            f.write(report)
        logging.info(f"Coverage report saved to {report_path}")