🎓 Academic AI Assistant: University Intent Classifier
This project is a Natural Language Processing (NLP) based chatbot developed to understand and respond to administrative, academic, and financial inquiries from university students. The model utilizes machine learning techniques to classify user intents with high precision.

🚀 Key Features
High Accuracy: Achieves 80%+ success rate on university-specific datasets using the LinearSVC algorithm.

Advanced Text Preprocessing: Robust cleaning and Lemmatization powered by the NLTK library.

Weighted Vectorization: Advanced analysis of word patterns using TF-IDF and N-Gram (1, 2) techniques.

Live Terminal Interface: A dynamic, real-time chat loop for seamless user interaction.

🛠️ Tech Stack
Language: Python 3.x

Data Manipulation: Pandas

Machine Learning: Scikit-learn (LinearSVC, TfidfVectorizer)

NLP: NLTK (WordNetLemmatizer)

Data Format: JSON

📦 Installation
Follow these steps to set up and run the chatbot on your local machine:

Clone the repository:

Bash
git clone https://github.com/yourusername/Academic-AI-Assistant.git
cd Academic-AI-Assistant
Install dependencies:

Bash
pip install -r requirements.txt
Launch the chatbot:

Bash
python main.py
📊 Model Performance
The model is optimized to remain stable even with small or imbalanced datasets:

Algorithm: Linear Support Vector Classification (LinearSVC)

Vectorizer: TF-IDF (Sublinear TF scaling enabled)

Test Accuracy: ~80.72%

📂 Project Structure
Plaintext
├── main.py            # Model training and chat loop
├── intents.json       # Training data (patterns and responses)
├── requirements.txt   # List of dependencies
└── README.md          # Project documentation
📝 Example Usage
User: How can I pay my fees?

🎯 Future Roadmap
[ ] Wrap the model as an API using FastAPI or Flask.

[ ] Integrate the backend with a Flutter mobile application for a real-world UI experience.

[ ] Expand the dataset to push accuracy beyond 95%.
