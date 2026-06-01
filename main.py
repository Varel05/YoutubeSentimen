import os
import json
import pandas as pd
import numpy as np
import requests
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer, tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# ==========================================
# KONFIGURASI GLOBAL
# ==========================================
MAX_WORDS = 10000
MAX_LEN = 100
API_KEY = "DEPAN_API_KEY_YOUTUBE_ANDA_DISINI"
VIDEO_ID = "VIDEO_ID_STREAMING_YOUTUBE" 

# ==========================================
# 1. TRAINING MODEL (DISESUAIKAN DENGAN DATASET ANDA)
# ==========================================
def train_lstm_model():
    print("--- Memulai Proses Training Model LSTM ---")
    
    # Path menuju file dataset Anda
    data_path = 'data_training/raw_comments.xlsx - Sheet1.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: File {data_path} tidak ditemukan. Pastikan folder dan nama file sudah sesuai.")
        return None, None
        
    # Membaca file CSV
    df = pd.read_csv(data_path)
    
    # Membersihkan baris yang kolom 'comment' atau 'label'-nya kosong
    df = df.dropna(subset=['comment', 'label'])
    
    # Memastikan label bertipe integer (0, 1, 2)
    df['label'] = df['label'].astype(int)
    
    # Mengambil nilai teks komentar dan label
    X = df['comment'].astype(str).values
    y = df['label'].values
    
    # Konversi label numerik (0,1,2) langsung ke format Categorical (One-Hot Encoding)
    y_categorical = to_categorical(y, num_classes=3)
    
    # Tokenisasi Teks Komentar
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X)
    
    # Simpan Tokenizer ke file JSON
    with open('tokenizer.json', 'w', encoding='utf-8') as f:
        f.write(json.dumps(tokenizer.to_json(), ensure_ascii=False))
        
    # Sequence & Padding
    sequences = tokenizer.texts_to_sequences(X)
    X_padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    # Split Data Training dan Validasi (80% : 20%)
    X_train, X_val, y_train, y_val = train_test_split(X_padded, y_categorical, test_size=0.2, random_state=42)
    
    # Arsitektur Model LSTM
    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=64, input_length=MAX_LEN),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(3, activation='softmax') # Output 3 kelas: 0=Negatif, 1=Netral, 2=Positif
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Proses Training
    print("Training sedang berjalan...")
    model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_val, y_val))
    
    # Simpan Hasil Model
    model.save('lstm_sentiment_model.h5')
    print("Model dan Tokenizer berhasil disimpan!")
    return model, tokenizer

# ==========================================
# 2. MENGAMBIL DATA TESTING DARI YOUTUBE API
# ==========================================
def get_youtube_comments(video_id, api_key):
    print(f"\n--- Mengambil Komentar dari YouTube Video ID: {video_id} ---")
    url = f"https://www.googleapis.com/youtube/v3/commentThreads"
    
    params = {
        'part': 'snippet',
        'videoId': video_id,
        'key': api_key,
        'maxResults': 50,  
        'order': 'time'
    }
    
    response = requests.get(url, params=params)
    
    if response.status_code != 200:
        print("Gagal mengambil data dari YouTube API. Periksa API Key atau Video ID Anda.")
        return []
        
    data = response.json()
    comments = []
    for item in data.get('items', []):
        comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
        comments.append(comment)
        
    return comments

# ==========================================
# 3. TESTING / PREDIKSI DATA YOUTUBE
# ==========================================
def analyze_youtube_sentiment():
    # Load Model dan Tokenizer
    if not os.path.exists('lstm_sentiment_model.h5') or not os.path.exists('tokenizer.json'):
        print("Model belum dilatih. Menjalankan proses training terlebih dahulu...")
        model, tokenizer = train_lstm_model()
        if model is None: return
    else:
        print("Memuat Model dan Tokenizer yang sudah ada...")
        model = load_model('lstm_sentiment_model.h5')
        with open('tokenizer.json') as f:
            data = json.load(f)
            tokenizer = tokenizer_from_json(data)
            
    # Pemetaan Label sesuai dengan isi dataset Anda
    labels_map = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}
    
    # Ambil komentar dari YouTube API
    youtube_comments = get_youtube_comments(VIDEO_ID, API_KEY)
    
    if not youtube_comments:
        print("Tidak ada komentar YouTube untuk diuji.")
        return
        
    print(f"\nBerhasil mengambil {len(youtube_comments)} komentar. Memulai prediksi...\n")
    print(f"{'No':<4} | {'Komentar YouTube Testing':<50} | {'Prediksi Sentimen':<15}")
    print("-" * 75)
    
    # Preprocessing data testing dari YouTube
    sequences = tokenizer.texts_to_sequences(youtube_comments)
    padded_sequences = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    # Prediksi menggunakan model LSTM
    predictions = model.predict(padded_sequences, verbose=0)
    
    for i, comment in enumerate(youtube_comments):
        pred_class = np.argmax(predictions[i])
        sentiment = labels_map[pred_class]
        
        # Merapikan tampilan teks komentar di terminal
        short_comment = comment.replace('\n', ' ')
        short_comment = (short_comment[:47] + '...') if len(short_comment) > 50 else short_comment
        
        print(f"{i+1:<4} | {short_comment:<50} | {sentiment:<15}")

if __name__ == '__main__':
    analyze_youtube_sentiment()