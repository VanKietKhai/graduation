"""
Đo tần số lấy mẫu THẬT của giàn 608 (mục 4.1 phiếu: "fs thật chưa đo").

Cách dùng (MacBook, ESP32 đã nạp firmware giam_sat_vong_bi.ino, đóng Arduino IDE trước):
    pip3 install pyserial
    python3 do_fs.py --port /dev/cu.wchusbserial110 --seconds 300

Script đếm số mẫu nhận được của từng kênh theo bộ đếm seq trong gói tin,
chia cho thời gian đo bằng đồng hồ của máy tính. Đo 5 phút cho sai số < 0,01 %.
Kết quả in ra màn hình và lưu vào do_fs_ket_qua.json.
"""
import argparse, json, struct, time
import serial

MAGIC = b"BRG"
TEN = {1: "piezo", 2: "mic", 3: "rpm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=2_000_000)
    ap.add_argument("--seconds", type=float, default=300)
    a = ap.parse_args()

    s = serial.Serial(a.port, a.baud, timeout=0.1)
    s.reset_input_buffer()
    buf = bytearray()
    first = {}   # kênh -> (t_host, seq đầu)
    last = {}    # kênh -> (t_host, seq cuối + n)
    lost = {1: 0, 2: 0, 3: 0}
    expect = {}
    rpms = []
    t_end = time.monotonic() + a.seconds
    t_print = time.monotonic() + 10
    print(f"Đang đo {a.seconds:.0f} s, đừng rút cáp...")
    while time.monotonic() < t_end:
        buf += s.read(65536)
        now = time.monotonic()
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                del buf[:-2]
                break
            if i:
                del buf[:i]
            if len(buf) < 10:
                break
            typ, n, seq = struct.unpack_from("<BHI", buf, 3)
            if typ not in TEN or n > 4096:
                del buf[:3]
                continue
            if len(buf) < 10 + 2 * n:
                break
            if typ == 3:
                rpms.append(struct.unpack_from("<h", buf, 10)[0])
            step = 1 if typ == 3 else n
            if typ in expect and seq != expect[typ]:
                lost[typ] += 1
            expect[typ] = seq + step
            first.setdefault(typ, (now, seq))
            last[typ] = (now, seq + step)
            del buf[:10 + 2 * n]
        if now > t_print:
            t_print = now + 10
            print(f"  còn {t_end - now:5.0f} s · gói mất: piezo {lost[1]}, mic {lost[2]}")

    kq = {}
    for typ, ten in TEN.items():
        if typ in first and typ in last and last[typ][0] > first[typ][0]:
            dt = last[typ][0] - first[typ][0]
            mau = last[typ][1] - first[typ][1]
            kq[ten] = {"fs_Hz": round(mau / dt, 2), "so_mau": mau, "thoi_gian_s": round(dt, 2),
                       "goi_mat": lost[typ]}
    if rpms:
        r = sorted(x for x in rpms if x > 0)
        if r:
            kq["rpm"]["trung_vi"] = r[len(r) // 2]
    print(json.dumps(kq, ensure_ascii=False, indent=2))
    json.dump(kq, open("do_fs_ket_qua.json", "w"), ensure_ascii=False, indent=2)
    print("Đã lưu do_fs_ket_qua.json. Ghi fs của piezo vào mục 4.1 phiếu.")


if __name__ == "__main__":
    main()
