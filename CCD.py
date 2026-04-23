"""CCD.py

Simulasi Cyclic Coordinate Descent (CCD) untuk Inverse Kinematics 2D.

Cara pakai:
- Jalankan file ini dengan Python.
- Jendela visual akan menampilkan lengan robot 2D yang mencoba mencapai target.
- Anda bisa mengganti nilai target_x dan target_y di bagian MAIN.
"""

import math
# Matplotlib dipakai untuk menggambar simulasi lengan dan target.
import matplotlib.pyplot as plt
# FuncAnimation dipakai untuk membuat animasi iteratif.
from matplotlib.animation import FuncAnimation


# Fungsi ini menghitung jarak Euclidean antara dua titik 2D.
def distance(point_a, point_b):
    # Ambil selisih koordinat x.
    dx = point_b[0] - point_a[0]
    # Ambil selisih koordinat y.
    dy = point_b[1] - point_a[1]
    # Kembalikan akar dari jumlah kuadrat selisih.
    return math.sqrt(dx * dx + dy * dy)


# Fungsi ini membatasi nilai agar tetap berada di antara minimum dan maksimum.
def clamp(value, minimum, maximum):
    # Jika nilai lebih kecil dari minimum, kembalikan minimum.
    if value < minimum:
        return minimum
    # Jika nilai lebih besar dari maksimum, kembalikan maksimum.
    if value > maximum:
        return maximum
    # Jika masih di dalam rentang, kembalikan nilai asli.
    return value


# Fungsi ini mengubah daftar sudut dan panjang segmen menjadi titik-titik joint.
def forward_kinematics(base_x, base_y, angles, lengths):
    # Simpan titik awal pada base.
    points = [(base_x, base_y)]
    # Simpan sudut kumulatif agar orientasi setiap segmen benar.
    total_angle = 0.0
    # Hitung posisi setiap joint secara berurutan.
    for angle, length in zip(angles, lengths):
        # Tambahkan sudut segmen saat ini ke sudut total.
        total_angle += angle
        # Hitung posisi joint baru berdasarkan panjang segmen.
        new_x = points[-1][0] + length * math.cos(total_angle)
        # Hitung posisi joint baru berdasarkan sudut total.
        new_y = points[-1][1] + length * math.sin(total_angle)
        # Tambahkan joint baru ke daftar titik.
        points.append((new_x, new_y))
    # Kembalikan semua titik dari base sampai end effector.
    return points


# Fungsi ini menjalankan satu iterasi CCD dari ujung lengan ke arah base.
def ccd_iteration(angles, lengths, target, base_x, base_y, angle_limit=None, rotation_gain=1.0):
    # Hitung titik-titik saat ini dari konfigurasi lengan.
    points = forward_kinematics(base_x, base_y, angles, lengths)
    # Simpan posisi end effector sebelum update.
    end_effector = points[-1]

    # Iterasi dari joint paling belakang ke joint paling depan.
    for joint_index in range(len(angles) - 1, -1, -1):
        # Ambil posisi joint yang sedang diproses.
        joint_position = points[joint_index]

        # Vektor dari joint ke end effector.
        to_end_x = end_effector[0] - joint_position[0]
        # Vektor dari joint ke end effector.
        to_end_y = end_effector[1] - joint_position[1]

        # Vektor dari joint ke target.
        to_target_x = target[0] - joint_position[0]
        # Vektor dari joint ke target.
        to_target_y = target[1] - joint_position[1]

        # Hitung panjang kedua vektor agar bisa dinormalisasi.
        end_length = math.sqrt(to_end_x * to_end_x + to_end_y * to_end_y)
        # Hitung panjang kedua vektor agar bisa dinormalisasi.
        target_length = math.sqrt(to_target_x * to_target_x + to_target_y * to_target_y)

        # Jika salah satu vektor terlalu kecil, lanjut ke joint berikutnya.
        if end_length < 1e-9 or target_length < 1e-9:
            continue

        # Normalisasi vektor ke end effector.
        to_end_x /= end_length
        # Normalisasi vektor ke end effector.
        to_end_y /= end_length
        # Normalisasi vektor ke target.
        to_target_x /= target_length
        # Normalisasi vektor ke target.
        to_target_y /= target_length

        # Dot product dipakai untuk mencari sudut antar dua vektor.
        dot_product = to_end_x * to_target_x + to_end_y * to_target_y
        # Clamp agar nilai aman untuk fungsi acos.
        dot_product = clamp(dot_product, -1.0, 1.0)
        # Sudut antara arah end effector dan arah target.
        rotation = math.acos(dot_product)

        # Cross product 2D dipakai untuk menentukan arah rotasi.
        cross_product = to_end_x * to_target_y - to_end_y * to_target_x
        # Jika cross product negatif, rotasi diputar ke arah sebaliknya.
        if cross_product < 0:
            rotation = -rotation

        # Perkecil rotasi agar gerakan lebih halus dan lebih mudah dilihat.
        rotation *= rotation_gain
        # Tambahkan rotasi ke joint saat ini.
        angles[joint_index] += rotation

        # Jika ada batas sudut, jaga agar joint tetap realistis.
        if angle_limit is not None:
            lower_bound, upper_bound = angle_limit
            angles[joint_index] = clamp(angles[joint_index], lower_bound, upper_bound)

        # Hitung ulang semua titik setelah joint berubah.
        points = forward_kinematics(base_x, base_y, angles, lengths)
        # Update posisi end effector terbaru.
        end_effector = points[-1]

    # Kembalikan sudut baru dan titik-titik terbaru.
    return angles, points


# Fungsi ini menjalankan simulasi dan menampilkan animasi.
def run_simulation():
    # Posisi base lengan.
    base_x = 0.0
    # Posisi base lengan.
    base_y = 0.0

    # Panjang tiap lengan.
    lengths = [2.0, 1.6, 1.2, 1.0]
    # Sudut awal tiap joint dalam radian.
    angles = [0.2, -0.5, 0.3, 0.1]

    # Target default yang ingin dicapai end effector.
    target_state = {"x": 4.0, "y": 3.0}
    # Batas sudut sederhana agar gerakan tidak terlalu liar.
    # dikonversi ke derajat -180 sampai 180
    angle_limit = (-180, 180)

    # Parameter iterasi CCD.
    max_steps = 180
    # Batas error agar dianggap sudah cukup dekat ke target.
    tolerance = 0.01

    # Siapkan kanvas gambar.
    fig, ax = plt.subplots(figsize=(7, 7))
    # Pastikan rasio skala sumbu sama agar lengan tidak terlihat terdistorsi.
    ax.set_aspect("equal", adjustable="box")
    # Atur batas tampilan sumbu x.
    ax.set_xlim(-5, 5)
    # Atur batas tampilan sumbu y.
    ax.set_ylim(-5, 5)
    # Aktifkan grid agar lebih mudah membaca posisi.
    ax.grid(True, linestyle="--", alpha=0.4)

    # Garis untuk lengan robot.
    arm_line, = ax.plot([], [], "o-", linewidth=4, markersize=8)
    # Titik target digambar sebagai bintang merah.
    target_point, = ax.plot([], [], "r*", markersize=15)
    # Teks status untuk menampilkan error dan iterasi.
    status_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")

    # Hitung panjang total lengan untuk mengecek apakah target masih terjangkau.
    total_length = sum(lengths)
    # Ambil jarak base ke target.
    target_distance = distance((base_x, base_y), (target_state["x"], target_state["y"]))

    # Jika target terlalu jauh, geser target ke radius maksimum yang bisa dijangkau.
    if target_distance > total_length:
        # Hitung faktor skala agar target tetap searah tetapi berada dalam jangkauan.
        scale = total_length / target_distance
        # Skala koordinat x target.
        target_state["x"] = base_x + (target_state["x"] - base_x) * scale
        # Skala koordinat y target.
        target_state["y"] = base_y + (target_state["y"] - base_y) * scale

    # Variabel status simulasi.
    state = {"step": 0, "reached": False}

    # Fungsi ini memindahkan target ketika user klik di area plot.
    def on_click(event):
        # Abaikan klik jika tidak terjadi di dalam area plot.
        if event.inaxes != ax:
            return
        # Ambil posisi klik pada sumbu x.
        target_state["x"] = float(event.xdata)
        # Ambil posisi klik pada sumbu y.
        target_state["y"] = float(event.ydata)
        # Reset iterasi dan status agar lengan mengejar target baru dari awal.
        state["step"] = 0
        state["reached"] = False

    # Hubungkan event klik mouse ke fungsi on_click.
    fig.canvas.mpl_connect("button_press_event", on_click)

    # Fungsi update dipanggil oleh animator pada setiap frame.
    def update(frame):
        # Ambil nilai sudut terbaru dari variabel luar.
        nonlocal angles
        # Bentuk target terbaru dari state agar bisa dipindah dengan klik.
        target = (target_state["x"], target_state["y"])
        # Jika target sudah tercapai, jangan tambah iterasi lagi.
        if state["reached"]:
            points = forward_kinematics(base_x, base_y, angles, lengths)
        else:
            # Jalankan satu iterasi CCD.
            angles, points = ccd_iteration(angles, lengths, target, base_x, base_y, angle_limit, rotation_gain=0.35)
        # Ambil x dari semua titik joint.
        xs = [point[0] for point in points]
        # Ambil y dari semua titik joint.
        ys = [point[1] for point in points]
        # Perbarui data garis lengan.
        arm_line.set_data(xs, ys)
        # Perbarui posisi target.
        target_point.set_data([target[0]], [target[1]])
        # Hitung error jarak end effector ke target.
        current_error = distance(points[-1], target)
        # Saat sudah cukup dekat, anggap tercapai dan bekukan iterasi.
        if current_error <= tolerance:
            current_error = 0.0
            state["reached"] = True
        # Perbarui teks status.
        status_text.set_text(f"CCD Iteration: {state['step']}\nError: {current_error:.4f}")
        # Tambah penghitung langkah hanya saat masih mengejar target.
        if not state["reached"]:
            state["step"] += 1
        # Kembalikan objek visual yang berubah.
        return arm_line, target_point, status_text

    # Buat animasi dengan interval tertentu.
    animation = FuncAnimation(fig, update, frames=max_steps, interval=140, blit=False, repeat=True)
    # Tampilkan judul plot.
    ax.set_title("Simulasi Cyclic Coordinate Descent (CCD) - Inverse Kinematics 2D")
    # Tampilkan jendela grafis.
    plt.show()


# Titik masuk program ketika file dijalankan langsung.
if __name__ == "__main__":
    # Panggil fungsi utama simulasi.
    run_simulation()
