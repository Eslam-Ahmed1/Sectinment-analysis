from flask import render_template,Flask ,request
import joblib
import time
lr_model=joblib.load("./sentimentModel/lr_model.pkl")
vectorizer=joblib.load("./sentimentModel/tfidf_vectorizer.pkl")

app=Flask(__name__)
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():
    if request.method=="POST":
        time.sleep(1.5) # Artificially delay the response to see the button animation
        message=request.form['user_review']
        prediction=lr_model.predict(vectorizer.transform([message]))
        sentiment=prediction[0]
        confidence=lr_model.predict_proba(vectorizer.transform([message]))[0].max()
        return render_template("index.html",message=message,sentiment=sentiment,confidence=confidence)
    else:
        return render_template("index.html")
if __name__=="__main__":
    app.run(debug=True)
     
    
    
