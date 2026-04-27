import pandas as pd
import json
import re
import nltk
import random # Cevap seçmek için lazım
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Veri Hazırlığı
with open('intents.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

df = pd.json_normalize(data['intents'])
df_exploded = df.explode('text')

def clean_text(text):
    text = str(text).lower() 
    text = re.sub(r"[^a-z\s]", "", text) 
    return text.strip()

lemmatizer = WordNetLemmatizer()
nltk.download('wordnet', quiet=True)

processed_text = [] 
for sentence in df_exploded["text"]:
    cleaned = clean_text(sentence)
    lem_words = [lemmatizer.lemmatize(w) for w in cleaned.split()]
    processed_text.append(" ".join(lem_words))

# 2. Model Eğitimi (LinearSVC)
model_tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)
X = model_tfidf.fit_transform(processed_text)
y = df_exploded["intent"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearSVC(C=1.0, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# 3. CHATBOT CEVAP FONKSİYONU
def get_bot_response(user_input):
    # Girişi temizle ve kökle
    cleaned = clean_text(user_input)
    lem_input = " ".join([lemmatizer.lemmatize(w) for w in cleaned.split()])
    
    # Tahmin et
    input_vector = model_tfidf.transform([lem_input])
    tag = model.predict(input_vector)[0]
    
    # JSON içinde bu tag'e ait cevapları bul ve rastgele birini seç
    for intent in data['intents']:
        if intent['intent'] == tag: # Senin setinde 'intent' olduğu için böyle
            return random.choice(intent['responses']), tag
            
    return "I'm sorry, I couldn't understand that. Can you rephrase?", tag

# 4. CANLI SOHBET DÖNGÜSÜ (Terminal Chat)
print("-" * 50)
print("UNIVERSITY BOT CANLI SOHBET BAŞLADI! (Çıkmak için 'quit' yaz)")
print(f"Model Başarı Oranı: %{accuracy_score(y_test, model.predict(X_test))*100:.2f}")
print("-" * 50)

while True:
    user_msg = input("Siz: ")
    if user_msg.lower() in ["quit", "exit", "bye", "kapat"]:
        print("Bot: Görüşürüz, kendine iyi bak!")
        break
    
    yanit, niyet = get_bot_response(user_msg)
    print(f"Bot ({niyet}): {yanit}")