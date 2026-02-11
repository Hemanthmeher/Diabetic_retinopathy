import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
import requests
from flask import Flask, request, render_template, redirect, url_for
from cloudant.client import Cloudant

# 1. Load the saved model and initialize Flask
model = load_model(r"Updated-Xception-diabetic-retinopathy.h5")
app = Flask(__name__)

# 2. Database Connection (Cloudant)
# Replace 'username' and 'apikey' with your actual credentials
client = Cloudant.iam('ef42d117-4527-41cf-a5ab-33a2bb72af7b-bluemix', 'rgUWduF8Q6Uxd9xId2YidLnCjjopY-eAQ0xpk5WMPCS7', connect=True)
my_database = client.create_database('my_database')

# 3. Routes for Navigation
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/index.html')
def home():
    return render_template('index.html')

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/logout')
def logout():
    return render_template('logout.html')

# 4. Registration Logic
@app.route('/afterreg', methods=['POST'])
def afterreg():
    x = [x for x in request.form.values()]
    data = {
        '_id': x[1], # Using email or ID as the unique identifier
        'name': x[0],
        'psw': x[2]
    }
    
    query = {'_id': {'$eq': data['_id']}}
    docs = my_database.get_query_result(query)
    
    if len(docs.all()) == 0:
        my_database.create_document(data)
        return render_template('register.html', pred="Registration Successful, please login using your details")
    else:
        return render_template('register.html', pred="You are already a member, please login using your details")

# 5. Login Logic
@app.route('/afterlogin', methods=['POST'])
def afterlogin():
    user = request.form['_id']
    passw = request.form['psw']
    
    query = {'_id': {'$eq': user}}
    docs = my_database.get_query_result(query)
    
    if len(docs.all()) == 0:
        return render_template('login.html', pred="The username is not found.")
    else:
        # Check if password matches (Note: In production, use hashed passwords)
        if (user == docs[0][0]['_id'] and passw == docs[0][0]['psw']):
            return redirect(url_for('prediction'))
        else:
            print('Invalid User')
            return render_template('login.html', pred="Invalid Credentials")

@app.route('/prediction')
def prediction():
    return render_template('prediction.html')

# 6. Prediction Logic (The Core ML Part)
@app.route('/result', methods=["GET", "POST"])
def res():
    if request.method == "POST":
        f = request.files['image']
        basepath = os.path.dirname(__file__)
        filepath = os.path.join(basepath, 'uploads', f.filename)
        f.save(filepath)
        
        # Image Preprocessing
        img = image.load_img(filepath, target_size=(299, 299))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0) # Add batch dimension
        
        img_data = preprocess_input(x)
        prediction = np.argmax(model.predict(img_data), axis=1)
        
        # Classes
        index = ['No Diabetic Retinopathy', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
        result = str(index[prediction[0]])
        
        return render_template('prediction.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)