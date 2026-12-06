#!/usr/bin/env python3
"""
Session logger for the v2 firmware (RECORD_MODE 1).

Reads the ESP32 serial stream and writes one folder per session:

    data/<subject>/<session>/
        ecg.csv       raw ECG, 250 Hz   (seq, t_ms, raw, peak, leads_off, button)
        rr.csv        every R-R interval (t_ms, rr_ms, accepted)
        summary.csv   1 Hz features      (see S_COLS)
        events.csv    phases, Borg CR10 ratings, grip strength, notes
        meta.json     subject details (fill in the blanks after the session)

Keyboard commands (type, then Enter):
    b            start seated BASELINE (sends 'B' to the device)
    t            start TASK
    r            start RECOVERY
    i            idle
    0..10        Borg CR10 rating said by the subject (e.g. 3, 4.5, 7)
    g <kg>       grip-strength reading, e.g.  g 38.5
    n <text>     free note, e.g.  n electrode re-attached
    s            status (ECG rate, drops, last HR/HRV)
    q            stop and save

Usage:
    pip install pyserial
    python logger.py --port COM5 --subject S01 --session 1
    python logger.py --port /dev/ttyUSB0 --subject S01 --session 2
"""

import argparse
import csv
import datetime as dt
import json
import os
import sys
import threading
import time

import serial  # pip install pyserial

ECG_COLS = ["seq", "t_ms", "raw", "peak", "leads_off", "button"]
RR_COLS = ["t_ms", "rr_ms", "accepted"]
S_COLS = ["t_ms", "phase", "button", "leads_off", "ppg_bpm", "ppg60", "hr60", "rmssd60",
          "sdnn60", "n_rr60", "act60", "act_std60", "gyro60", "temp", "base_ok",
          "f_hr_rel", "f_ln_rmssd", "f_ln_sdnn", "f_act", "f_act_std", "f_gyro",
          "f_temp_d", "p_fatigue", "alert", "infer_us", "q_drops"]
EVENT_COLS = ["host_time", "device_t_ms", "type", "value"]
PHASE_NAMES = {"b": ("B", "baseline"), "t": ("T", "task"), "r": ("R", "recovery"), "i": ("I", "idle")}


class Session:
    def __init__(self, ser, folder, rpe_interval_s):
        self.ser = ser
        self.folder = folder
        self.rpe_interval_s = rpe_interval_s
        self.stop = threading.Event()
        self.lock = threading.Lock()

        self.files = {}
        self.writers = {}
        for name, cols in [("ecg", ECG_COLS), ("rr", RR_COLS), ("summary", S_COLS), ("events", EVENT_COLS)]:
            f = open(os.path.join(folder, f"{name}.csv"), "w", newline="")
            w = csv.writer(f)
            w.writerow(cols)
            self.files[name], self.writers[name] = f, w

        self.last_t_ms = None
        self.first_seq = None
        self.first_seq_t = None
        self.last_seq = None
        self.last_ecg_t = None
        self.n_ecg = 0
        self.recent_ecg = []          # (host_time, seq) for the live rate in 's'
        self.n_rr = 0
        self.n_rr_ok = 0
        self.last_summary = None
        self.bad_lines = 0
        self.phase = "idle"
        self.phase_started = time.time()

    # ---------------- serial reading ----------------
    def reader(self):
        last_flush = time.time()
        while not self.stop.is_set():
            try:
                line = self.ser.readline()
            except serial.SerialException as e:
                print(f"\n[serial error] {e}")
                self.stop.set()
                break
            if not line:
                continue
            text = line.decode("ascii", errors="replace").strip()
            if not text:
                continue
            try:
                self.route(text)
            except (ValueError, IndexError):
                self.bad_lines += 1
            if time.time() - last_flush > 1.0:
                with self.lock:
                    for f in self.files.values():
                        f.flush()
                last_flush = time.time()

    def route(self, text):
        tag = text[0]
        parts = text.split(",")
        if tag == "E" and len(parts) == 5:
            seq, t_ms, raw, flags = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            with self.lock:
                self.writers["ecg"].writerow([seq, t_ms, raw, flags & 1, (flags >> 1) & 1, (flags >> 2) & 1])
            if self.first_seq is None:
                self.first_seq, self.first_seq_t = seq, t_ms
            self.last_seq = seq
            self.last_ecg_t = t_ms
            self.last_t_ms = t_ms
            self.n_ecg += 1
            self.recent_ecg.append((time.time(), seq))
            if len(self.recent_ecg) > 5000:
                self.recent_ecg = self.recent_ecg[-2500:]
        elif tag == "R" and len(parts) == 4:
            with self.lock:
                self.writers["rr"].writerow(parts[1:])
            self.n_rr += 1
            self.n_rr_ok += int(parts[3])
        elif tag == "S" and len(parts) == len(S_COLS) + 1:
            with self.lock:
                self.writers["summary"].writerow(parts[1:])
            self.last_summary = dict(zip(S_COLS, parts[1:]))
            self.last_t_ms = int(parts[1])
        elif tag == "#":
            print(f"\n[device] {text[1:]}")
        else:
            self.bad_lines += 1

    # ---------------- events ----------------
    def event(self, etype, value):
        row = [dt.datetime.now().isoformat(timespec="milliseconds"), self.last_t_ms, etype, value]
        with self.lock:
            self.writers["events"].writerow(row)
            self.files["events"].flush()
        print(f"  logged {etype} = {value} (device t_ms {self.last_t_ms})")

    def rpe_reminder(self):
        prompted = 0                  # prompts already given in the current task phase
        started = None
        while not self.stop.is_set():
            time.sleep(0.5)
            if self.phase != "task":
                prompted, started = 0, None
                continue
            if started != self.phase_started:
                prompted, started = 0, self.phase_started
            elapsed = time.time() - self.phase_started
            if elapsed >= (prompted + 1) * self.rpe_interval_s:
                prompted += 1
                print(f"\a\n>>> {elapsed / 60:.0f} min into task - ASK BORG CR10 NOW, type the number")

    def status(self):
        rate = float("nan")
        if len(self.recent_ecg) > 2:
            t0, s0 = self.recent_ecg[max(0, len(self.recent_ecg) - 2500)]
            t1, s1 = self.recent_ecg[-1]
            if t1 > t0:
                rate = (s1 - s0) / (t1 - t0)
        expected = (self.last_seq - self.first_seq + 1) if self.first_seq is not None else 0
        missing = expected - self.n_ecg
        s = self.last_summary or {}
        print(f"  phase={self.phase}  ECG rate~{rate:.1f} Hz  missing samples={missing} "
              f"({100 * missing / max(expected, 1):.2f}%)  RR ok {self.n_rr_ok}/{self.n_rr}  "
              f"hr60={s.get('hr60')}  rmssd60={s.get('rmssd60')}  base_ok={s.get('base_ok')}  "
              f"leads_off={s.get('leads_off')}")

    def report(self):
        expected = (self.last_seq - self.first_seq + 1) if self.first_seq is not None else 0
        missing = expected - self.n_ecg
        dur_s = (self.last_ecg_t - self.first_seq_t) / 1000 if self.first_seq is not None else 0
        rate = self.n_ecg / dur_s if dur_s > 0 else float("nan")
        qc = {
            "ecg_samples": self.n_ecg,
            "ecg_expected": expected,
            "ecg_missing_pct": round(100 * missing / max(expected, 1), 3),
            "ecg_effective_hz": round(rate, 2),
            "rr_total": self.n_rr,
            "rr_accepted_pct": round(100 * self.n_rr_ok / max(self.n_rr, 1), 1),
            "unparsed_lines": self.bad_lines,
        }
        print("\n=== Session QC ===")
        for k, v in qc.items():
            print(f"  {k}: {v}")
        ok = qc["ecg_missing_pct"] < 1.0 and qc["ecg_effective_hz"] > 245 and qc["rr_accepted_pct"] > 85
        print("  RESULT:", "PASS" if ok else "CHECK - see protocol section 6 before using this session")
        return qc

    def close(self):
        for f in self.files.values():
            f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--subject", required=True, help="e.g. S01 (never a real name)")
    ap.add_argument("--session", required=True, help="e.g. 1")
    ap.add_argument("--out", default="data")
    ap.add_argument("--rpe-interval", type=int, default=120, help="seconds between CR10 prompts")
    args = ap.parse_args()

    folder = os.path.join(args.out, args.subject, f"sess{args.session}")
    if os.path.exists(os.path.join(folder, "summary.csv")):
        sys.exit(f"{folder} already has data - use another --session number")
    os.makedirs(folder, exist_ok=True)

    meta = {
        "subject": args.subject, "session": args.session,
        "start": dt.datetime.now().isoformat(timespec="seconds"),
        "port": args.port, "baud": args.baud, "firmware": "v2",
        "age": None, "sex": None, "height_cm": None, "weight_kg": None,
        "dominant_hand": None, "sleep_hours_last_night": None,
        "caffeine_last_3h": None, "exercise_habit": None,
        "task": None, "task_load": None, "task_pace": None,
        "ecg_electrode_placement": None, "ppg_site": None, "imu_site": None,
        "room_temp_c": None, "notes": None,
    }
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    ser = serial.Serial(args.port, args.baud, timeout=0.5)
    time.sleep(2)                 # ESP32 resets when the port opens
    ser.reset_input_buffer()
    ser.write(b"H")

    sess = Session(ser, folder, args.rpe_interval)
    threading.Thread(target=sess.reader, daemon=True).start()
    threading.Thread(target=sess.rpe_reminder, daemon=True).start()

    print(f"Logging to {folder}. Commands: b t r i | 0-10 | g <kg> | n <text> | s | q")
    try:
        while not sess.stop.is_set():
            cmd = input("> ").strip()
            if not cmd:
                continue
            low = cmd.lower()
            if low in PHASE_NAMES:
                byte, name = PHASE_NAMES[low]
                ser.write(byte.encode())
                sess.phase, sess.phase_started = name, time.time()
                sess.event("phase", name)
            elif low == "s":
                sess.status()
            elif low == "q":
                break
            elif low.startswith("g "):
                sess.event("grip_kg", float(cmd[2:]))
            elif low.startswith("n "):
                sess.event("note", cmd[2:])
            else:
                try:
                    v = float(cmd)
                    if 0 <= v <= 10:
                        sess.event("rpe", v)
                    else:
                        print("  CR10 must be 0-10")
                except ValueError:
                    print("  unknown command")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        ser.write(b"I")
        time.sleep(0.5)
        sess.stop.set()
        time.sleep(0.6)
        qc = sess.report()
        meta["qc"] = qc
        meta["end"] = dt.datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        sess.close()
        ser.close()
        print(f"Saved. Now fill in the blanks in {folder}/meta.json")


if __name__ == "__main__":
    main()