import os, io, joblib, math, base64, binascii
from collections import Counter
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from .database import get_db
from .models_schema import TextInput

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# 1. Cargar Modelos
model = joblib.load("models/modelo_cifrado.pkl")
scaler = joblib.load("models/scaler_cifrado.pkl")

ALGORITMOS = {0: "Texto Plano", 1: "Caesar Cipher", 2: "ROT13", 3: "Base64", 4: "XOR Hexadecimal"}

# 2. Función para convertir Texto a 17 Variables Matemáticas
def extract_features(t: str):
    longitud = len(t)
    if longitud == 0: return [0]*17
    
    counts = Counter(t)
    entropia = -sum((c/longitud) * math.log2(c/longitud) for c in counts.values())
    
    freq_mayusculas = sum(1 for c in t if c.isupper()) / longitud
    freq_minusculas = sum(1 for c in t if c.islower()) / longitud
    freq_numeros = sum(1 for c in t if c.isdigit()) / longitud
    freq_espacios = sum(1 for c in t if c.isspace()) / longitud
    proporcion_alpha = sum(1 for c in t if c.isalpha()) / longitud
    freq_especiales = sum(1 for c in t if not c.isalpha() and not c.isdigit() and not c.isspace()) / longitud
    
    ascii_vals = [ord(c) for c in t]
    media_ascii = sum(ascii_vals) / longitud
    varianza_ascii = sum((x - media_ascii)**2 for x in ascii_vals) / longitud
    
    freqs = sorted([c/longitud for c in counts.values()], reverse=True)
    freq_char_top1 = freqs[0] if len(freqs) > 0 else 0
    freq_char_top2 = freqs[1] if len(freqs) > 1 else 0
    
    return [
        longitud, entropia, freq_mayusculas, freq_minusculas, freq_numeros, freq_espacios, freq_especiales, 
        min(ascii_vals), max(ascii_vals), media_ascii, varianza_ascii, 
        freq_char_top1, freq_char_top2, 1 if t.endswith('=') else 0, proporcion_alpha, len(counts), len(counts)/longitud
    ]

# 3. Función para Descifrar según la IA
def decrypt_message(text: str, clase: int):
    try:
        if clase == 0: return text
        elif clase == 1 or clase == 2: # Caesar o ROT13
            best_dec = text
            best_score = -1
            for shift in range(26):
                dec = "".join([chr((ord(c)-65-shift)%26+65) if c.isupper() else chr((ord(c)-97-shift)%26+97) if c.islower() else c for c in text])
                # Puntuamos según letras comunes en español
                score = sum(1 for ch in dec.lower() if ch in 'eaosrnidlctum ')
                if score > best_score:
                    best_score, best_dec = score, dec
            return best_dec
        elif clase == 3: # Base64
            return base64.b64decode(text).decode('utf-8', errors='ignore')
        elif clase == 4: # XOR Hexadecimal
            b = binascii.unhexlify(text)
            best_dec, best_score = "", -1
            valid_chars = set(b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789.,;!?\xe1\xe9\xed\xf3\xfa')
            for key in range(256):
                dec = bytes([x ^ key for x in b])
                score = sum(1 for c in dec if c in valid_chars)
                if score > best_score:
                    best_score, best_dec = score, dec
            return best_dec.decode('utf-8', errors='ignore')
    except:
        return "Error al descifrar (Formato corrupto)"

# 4. Endpoint
@app.post("/analyze")
async def analyze_text(data: TextInput, db = Depends(get_db)):
    if not data.texto.strip():
        raise HTTPException(status_code=400, detail="El texto está vacío")

    features = extract_features(data.texto)
    X_scaled = scaler.transform([features])
    prediccion_array = model.predict(X_scaled)[0]
    clase_predicha = int(prediccion_array.argmax())
    nombre_algoritmo = ALGORITMOS[clase_predicha]
    
    mensaje_descifrado = decrypt_message(data.texto, clase_predicha)
    
    resultado = {
        "texto_original": data.texto,
        "algoritmo": nombre_algoritmo,
        "texto_descifrado": mensaje_descifrado,
        "fecha": datetime.now()
    }
    
    await db.history.insert_one(resultado)
    resultado.pop('_id', None) # Quitar ID de Mongo
    
    return resultado