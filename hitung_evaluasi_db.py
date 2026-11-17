import sqlite3

DB_NAME = "sistem_pakar.db"

def evaluasi_dari_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    # Mengambil semua riwayat skrining yang tersimpan dari web
    cursor.execute("SELECT nama_responden, hasil_diagnosis, waktu FROM riwayat_skrining")
    rows = cursor.fetchall()
    
    conn.close()
    
    total_data = len(rows)
    print(f"=== LAPORAN EVALUASI PERFORMA SISTEM (DARI DATABASE) ===")
    print(f"Total Responden / Data Uji Tercatat : {total_data}\n")
    
    if total_data == 0:
        print("Belum ada data di database. Coba isi form web-nya terlebih dahulu!")
        return

    print("Daftar Riwayat Skrining Masuk:")
    for idx, row in enumerate(rows, 1):
        print(f"{idx}. Nama: {row[0]} | Diagnosa Sistem: {row[1]} | Waktu: {row[2]}")
        
    print("\n[Info] Data di atas siap direkap ke dalam tabel laporan akhir untuk menghitung Confusion Matrix (Accuracy, Precision, Recall) bersama dosen pembimbing.")

if __name__ == "__main__":
    evaluasi_dari_database()