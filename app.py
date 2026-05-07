# Importing all necessary libraries


import cv2
import os
from keras.utils import load_img, img_to_array
from keras.models import load_model
#from tensorflow.keras.utils import load_img, img_to_array
#from keras.preprocessing.image import load_img , img_to_array
from keras.preprocessing import image
import numpy as np
import shutil
import glob
from flask import Flask, redirect, url_for, request, render_template, flash
from tensorflow.keras.models import load_model
import random
import pymysql

from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, UserMixin, logout_user
 


app = Flask(__name__)
model_path = 'D:\HUMAN ACTIVTY RECOGNITION FINAL\human_activity_recognition_95_95.h5'
model = load_model(model_path)


app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///mydb.db'
app.config['SECRET_KEY'] = 'thisissecret'
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    fname = db.Column(db.String(80), nullable=False)
    lname = db.Column(db.String(120), nullable=False)
    password = db.Column(db.String(80), nullable=False)
    def __repr__(self):
        return '<User %r>' % self.username 
    
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()



@app.route("/register", methods=['GET', 'POST'])   
def register():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        username = request.form.get('uname')
        fname = request.form.get('fname')
        lname = request.form.get('lname')
        user = User(email=email, password=password, username=username, fname=fname, lname=lname)
        db.session.add(user)
        db.session.commit()
        flash('user has been registered successfully','success')
        return redirect('/login')
    return render_template("register.html")

@app.route("/login", methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and password == user.password:
            login_user(user)
            return redirect('/predict')
        else:
            flash('Invalid Credentials', 'warning')
            return redirect('/login')
    return render_template("login.html")






def Preprocess_video(videopath,save):

    labels = {'Archery': 0,
    'Beatboxing': 1,
    'Blowing Out Candles': 2,
    'Bouncing On Trampoline': 3,
    'Breakdancing': 4,
    'Brushing Hair': 5,
    'Canoeing or Kayaking': 6,
    'Capoeira': 7,
    'Cartwheeling': 8,
    'Catching or Throwing Baseball': 9,
    'Celebrating': 10,
    'Cheerleading': 11,
    'Chopping Wood': 12,
    'Cooking Sausages': 13,
    'Dancing Macarena': 14,
    'Deadlifting': 15,
    'Dribbling Basketball': 16,
    'Driving Car': 17,
    'Eating Cake': 18,
    'Exercising With an Exercise Ball': 19,
    'Feeding Birds': 20,
    'Finger Snapping': 21,
    'Hammer Throw': 22,
    'Headbanging': 23,
    'High Jump': 24,
    'Ice Climbing': 25,
    'Kitesurfing': 26,
    'Laughing': 27,
    'Making Pizza': 28,
    'Milking Cow': 29,
    'Opening Present': 30,
    'Paragliding': 31,
    'Playing Flute': 32,
    'Playing Keyboard': 33,
    'Roller Skating': 34,
    'Shoveling Snow': 35,
    'Side Kick': 36,
    'Slacklining': 37,
    'Snowboarding': 38,
    'Snowmobiling': 39,
    'Stretching Leg': 40,
    'Swinging On Something': 41,
    'Throwing Ball': 42,
    'Watering Plants': 43,
    'Welding': 44}

    key = list(labels.keys())
    value = list(labels.values())


    # Read the video from specified path
    cam = cv2.VideoCapture(videopath)
    # model=load_model('human_activity_recognition.h5')

    try:

        # creating a folder named data
        if not os.path.exists('data'):
            os.makedirs('data')
            
        if os.path.exists('data'):
            shutil.rmtree("data")
            os.makedirs('data')

    # if not created then raise error
    except OSError:
        print ('Error: Creating directory of data')

    # frame
    currentframe = 100

    while(True):

        # reading from frame
        ret,frame = cam.read()

        if ret:
            # if video is still left continue creating images
            name = 'data/frame' + str(currentframe) + '.jpg'

            # writing the extracted images
            cv2.imwrite(name, frame)




            img=load_img(name,target_size=(224,224))
            x=img_to_array(img)
            x=x/255
            x=np.expand_dims(x,axis=0)
            pred = np.argmax(model.predict(x)[0], axis=-1)

            pos = value.index(pred)
            lab = key[pos]

            img = cv2.imread(name)
            img = cv2.putText(img, lab, (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                       2, (255,0,0), 3, cv2.LINE_AA)

            cv2.imwrite(name, img)

            # increasing counter so that it will
            # show how many frames are created
            currentframe += 1
        else:
            break

    # Release all space and windows once done
    cam.release()
    cv2.destroyAllWindows()
    
    print("Frames creation successfully done.......")
    print("Video is preprocessing.......")
    
    img_array = []
    for filename in glob.glob('data/*.jpg'):
        img = cv2.imread(filename)
        height, width, layers = img.shape
        size = (width,height)
        img_array.append(img)


    out = cv2.VideoWriter(f'result/{save}.avi',cv2.VideoWriter_fourcc(*'DIVX'), 15, size)

    for i in range(len(img_array)):
        out.write(img_array[i])
    out.release()
    
    return f"Your result is ready {save}.avi"




@app.route('/',methods=['GET'])
def index():
    return render_template('index.html')



@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/About')
def About():
    return render_template('About.html')

#return render_template('index.html',data=Todos.query.all())


@app.route('/Model')
def Model():
    return render_template('Model.html')

@app.route('/predict',methods=['GET','POST'])
def upload():
    if request.method=='POST':
        img = request.form.get("file")
        
        if os.path.exists(img):
            save = random.randint(1, 10000000)
            pred = Preprocess_video(img , save) # return index
            return pred
        else:
            return "You entered incorrect path"
    return render_template("predict.html")



if __name__ == "__main__":
    app.run(debug=True)

