from pathlib import Path
import time

def get_temperatures() -> dict[str, float | None]:
    """Retourne les températures CPU (k10temp) et GPU RX 6600M (amdgpu) en °C."""
    temps = {
        "cpu": None,
        "gpu_edge": None,
        "gpu_junction": None,
        "gpu_mem": None,
    }

    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        name_file = hwmon / "name"
        if not name_file.exists():
            continue
        name = name_file.read_text().strip()

        if name == "k10temp":
            t = hwmon / "temp1_input"
            if t.exists():
                temps["cpu"] = int(t.read_text().strip()) / 1000.0

        # La RX 6600M possède temp2_input (junction), contrairement à l'iGPU
        elif name == "amdgpu" and (hwmon / "temp2_input").exists():
            for key, fname in [
                ("gpu_edge", "temp1_input"),
                ("gpu_junction", "temp2_input"),
                ("gpu_mem", "temp3_input"),
            ]:
                f = hwmon / fname
                if f.exists():
                    temps[key] = int(f.read_text().strip()) / 1000.0

    return temps


def wait_if_overheating(max_gpu_temp=78.0, resume_temp=68.0, check_interval=2.0):
    t = get_temperatures()
    gpu_temp = t["gpu_junction"] or t["gpu_edge"]
    if gpu_temp is not None and gpu_temp >= max_gpu_temp:
        print(f"[Thermique] GPU à {gpu_temp:.1f}°C >= {max_gpu_temp}°C, pause...")
        while gpu_temp is not None and gpu_temp > resume_temp:
            time.sleep(check_interval)
            t = get_temperatures()
            gpu_temp = t["gpu_junction"] or t["gpu_edge"]
        print(f"[Thermique] Reprise à {gpu_temp:.1f}°C")