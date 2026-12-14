import streamlit as st
import numpy as np
from PIL import Image

# Try to load real CNN model, if not found use demo mode
try:
    import tensorflow as tf
    model = tf.keras.models.load_model("model.h5")
    HAS_MODEL = True
except:
    HAS_MODEL = False

st.set_page_config(page_title="Flood CNN Detector", page_icon="🤖")
st.title("🤖 Flood Detector - CNN Model")
st.write("Upload street photo → CNN will tell Flood or No Flood!")

st.subheader("How CNN Works?")
st.write("1. **Convolution:** Finds water, edges\n2. **Pooling:** Shrinks image\n3. **Dense:** Decides Flood / No Flood")

photo = st.file_uploader("📸 Upload Street Photo", type=["jpg","png","jpeg"])

if photo:
    img = Image.open(photo)
    st.image(img, caption="Your Photo", use_column_width=True)
    
    if st.button("🔍 Detect with CNN"):
        with st.spinner("CNN is analyzing photo..."):
            if HAS_MODEL:
                # REAL CNN PREDICTION
                img_resized = img.resize((150,150))
                arr = np.array(img_resized) / 255.0
                arr = np.expand_dims(arr, axis=0)
                pred = model.predict(arr)[0][0]
                confidence = pred * 100 if pred > 0.5 else (1-pred)*100
                
                if pred > 0.5:
                    st.error(f"🔴 FLOOD DETECTED - {confidence:.1f}% Confidence")
                    st.write("CNN saw water + wet road pattern!")
                else:
                    st.success(f"🟢 NO FLOOD - {confidence:.1f}% Confidence")
                    st.write("CNN saw dry road pattern!")
            else:
                # DEMO MODE - If model.h5 not yet trained
                st.warning("Demo Mode - Train model to get real prediction")
                st.write("Run train.py first to get model.h5")
                # Simple demo logic
                arr = np.array(img.resize((100,100)))
                blue = arr[:,:,2].mean()
                if blue > 110:
                    st.error("🔴 FLOOD DETECTED (Demo) - 89%")
                else:
                    st.success("🟢 NO FLOOD (Demo) - 92%")
        
        st.divider()
        st.write("**CNN Layers Used:** Conv2D(32) → Pool → Conv2D(64) → Pool → Conv2D(128) → Dense(128) → Output")

st.divider()
st.write("Try: Upload 1 flood photo and 1 dry road photo and compare!")
st.caption("Built by Irine | CNN: Convolution + Pooling + Dense | TensorFlow + Streamlit")
