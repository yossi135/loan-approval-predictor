import streamlit as st 
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np 
import matplotlib.pyplot as plt 
from tensorflow.keras.preprocessing.image import img_to_array
# Load the model
st.set_page_config(page_title='Plant_Disease_Classification ✅',layout='wide')

@st.cache_resource
def load_plant_model():
    return load_model('final_model.keras')
   
model=load_plant_model()

def preprocess_image(img):
    img=Image.open(img)
    img=img.resize((224,224))
    img=img_to_array(img)
    img=np.expand_dims(img,axis=0)
    return img


classes = [
    'Apple__black_rot', 'Apple__healthy', 'Apple__rust', 'Apple__scab',
    'Coffee__cercospora_leaf_spot', 'Coffee__healthy','Coffee__rust',
    'Corn__common_rust','Corn__gray_leaf_spot','Corn__healthy',
    'Gauva__diseased','Gauva__healthy','Healthy','Powdery','Rust'
]
    


def predict(img):
    prediction=model.predict(preprocess_image(img))
    maxx_id=np.argmax(prediction)
    return classes[maxx_id] 

st.title("🌿 Plant Disease Classification")
uploaded_file=st.file_uploader('upload a leaf image👉',type=["jpg","jpeg","png"])

if uploaded_file:
    imge=Image.open(uploaded_file)
    st.image(imge,caption='uploaded image',use_column_width=True)

col1 ,col2=st.columns(2)
with col1:
  if st.button('Predict💡'):
         result=predict(uploaded_file)
         st.success(f"✅ Prediction:👉 **{result}**")
with col2:

  if st.button('Refresh🔄'):
    st.rerun()
    st.success("Cache Cleared Successfully!✅")

# python -m streamlit run interface_project.py  
