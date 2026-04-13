# 🎌 Anime Recommendation System

## 📌 Project Overview
This project is a **Content-Based Anime Recommendation System** that suggests similar anime based on user preferences.  
It uses **Natural Language Processing (TF-IDF)** and **Cosine Similarity** to recommend anime with similar genres and characteristics.

---

## 🚀 Features
- 🔍 Content-based filtering using genres
- 🧠 TF-IDF vectorization for feature extraction
- 📊 Cosine similarity for recommendation
- 🎨 Attractive and interactive Streamlit UI
- 🖼️ Anime posters displayed with recommendations
- ⚡ Fast and real-time recommendations

---

## 🛠️ Tech Stack
- **Python**
- **Pandas & NumPy**
- **Scikit-learn**
- **Streamlit**
- **Pickle (Model Saving)**

---

## 📂 Project Structure
Anime-Recommendation-System/
│
├── app2.py # Main Streamlit application (UI + recommendation logic)
├── anime.csv # Dataset containing anime details
├── cosine_sim.pkl # Precomputed cosine similarity matrix
├── indices.pkl # Mapping of anime titles to indices
├── tfidf.pkl # TF-IDF vectorizer model
├── requirements.txt # Required Python libraries
├── README.md # Project documentation


---

## ⚙️ How It Works

1. The dataset contains anime details like:
   - Name
   - Genre
   - Type
   - Rating

2. Genre text is converted into numerical form using:
   - **TF-IDF Vectorization**

3. Similarity between anime is calculated using:
   - **Cosine Similarity**

4. When a user selects an anime:
   - System finds most similar anime
   - Displays recommendations with posters

---

## ▶️ How to Run Locally

```bash
# Clone the repository
git clone https://github.com/your-username/Anime-Recommendation-System.git

# Go to project folder
cd Anime-Recommendation-System

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app2.py


🌐 Deployment

This project can be deployed using Streamlit Cloud:

Upload project to GitHub
Go to https://share.streamlit.io
Connect GitHub repo
Select app2.py
Click Deploy
📸 Output
User selects an anime from dropdown
System recommends similar anime
Displays:
Anime poster
Name
Rating
Type
📊 Evaluation

Since this is a content-based system, recommendations are based on:

Genre similarity
Text-based feature matching

The system ensures:

No duplicate/self recommendations
Relevant and meaningful outputs
🎯 Future Improvements
Add hybrid recommendation (content + collaborative)
Improve poster accuracy using APIs
Add user ratings system
Deploy using advanced UI frameworks
✨ Author

Developed by Aateuq Ansari

⭐ Conclusion

This project successfully demonstrates:

Real-world use of NLP in recommendation systems
Feature engineering using TF-IDF
Deployment of ML model with UI

It is a complete end-to-end machine learning project.