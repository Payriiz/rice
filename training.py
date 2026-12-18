import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# 1. Tentukan lokasi folder data di komputer
direktori_data = 'D:/KULIAH/SEMESTER 5/COMPUTER VISION/RICE DETECTION/Rice_Image_Dataset_OD'

# 2. Persiapan dan Augmentasi Data
ukuran_gambar = (100, 100)
ukuran_batch = 32

generator_data = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

data_latih = generator_data.flow_from_directory(
    direktori_data,
    target_size=ukuran_gambar,
    batch_size=ukuran_batch,
    class_mode='categorical',
    subset='training'
)

data_validasi = generator_data.flow_from_directory(
    direktori_data,
    target_size=ukuran_gambar,
    batch_size=ukuran_batch,
    class_mode='categorical',
    subset='validation'
)

# Menyimpan urutan nama kelas agar tidak lupa saat pengujian
np.save('nama_kelas.npy', data_latih.class_indices)

# 3. Membangun Arsitektur CNN
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(5, activation='softmax')) # 5 adalah jumlah jenis beras

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Melatih Komputer
print("Mulai melatih model...")
riwayat = model.fit(data_latih, epochs=15, validation_data=data_validasi)

# 5. Menyimpan Model
model.save('Model_Klasifikasi_Beras.h5')
print("\nSukses! Model berhasil disimpan dengan nama: Model_Klasifikasi_Beras.h5")

# 6. Menampilkan Grafik Hasil
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(riwayat.history['accuracy'], label='Akurasi Latih')
plt.plot(riwayat.history['val_accuracy'], label='Akurasi Validasi')
plt.title('Grafik Tingkat Akurasi')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(riwayat.history['loss'], label='Loss Latih')
plt.plot(riwayat.history['val_loss'], label='Loss Validasi')
plt.title('Grafik Persentase Kesalahan')
plt.legend()
plt.show()