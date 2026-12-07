from pathlib import Path
import cv2, joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/"models"/"pepaya.joblib"

st.set_page_config(page_title="Klasifikasi Kematangan Pepaya",page_icon="🍈",layout="wide")

def extract_features(pil_image):
    rgb=np.array(pil_image.convert("RGB"))
    h,w=rgb.shape[:2]
    ch,cw=int(h*.72),int(w*.72)
    y,x=max(0,(h-ch)//2),max(0,(w-cw)//2)
    crop=rgb[y:y+ch,x:x+cw]
    hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    H,S,V=[hsv[:,:,i].astype(np.float32) for i in range(3)]
    valid=(S>25)&(V>35)
    if valid.sum()<30: valid=np.ones(H.shape,dtype=bool)
    hv,sv,vv=H[valid],S[valid],V[valid]
    green=(hv>=30)&(hv<=85)
    yellow=(hv>=15)&(hv<35)
    orange=(hv>=5)&(hv<25)
    brown=(hv>=5)&(hv<=25)&(vv<155)
    n=max(len(hv),1)
    features=np.array([[hv.mean(),sv.mean(),vv.mean(),hv.std(),sv.std(),vv.std(),
        green.sum()/n,yellow.sum()/n,orange.sum()/n,brown.sum()/n]])
    ratios={"Hijau":green.sum()/n*100,"Kuning":yellow.sum()/n*100,
            "Oranye":orange.sum()/n*100,"Cokelat":brown.sum()/n*100}
    return features,ratios,crop

st.title("🍈 Papaya Ripeness Detection")
st.subheader("Aplikasi Klasifikasi Kematangan Buah Pepaya Berdasarkan Warna")
st.write("Unggah foto pepaya untuk memperkirakan tingkat kematangannya melalui karakteristik warna kulit buah.")

with st.sidebar:
    st.header("Petunjuk Penggunaan")
    st.markdown("1. Siapkan foto pepaya.\n2. Unggah foto JPG/PNG.\n3. Klik **Analisis Kematangan**.\n4. Lihat hasil dan grafik warna.")
    st.info("Gunakan foto yang terang, jelas, dan menampilkan kulit pepaya secara dominan.")

left,right=st.columns([1,1.2])
with left:
    upload=st.file_uploader("Unggah foto pepaya (JPG/JPEG/PNG)",type=["jpg","jpeg","png","webp"])
    image=None
    if upload:
        try:
            image=Image.open(upload).convert("RGB")
            st.image(image,caption="Foto pepaya yang diunggah",use_container_width=True)
        except Exception:
            st.error("Gambar tidak dapat dibaca. Pilih file JPG atau PNG.")
    run=st.button("🔍 Analisis Kematangan Pepaya",type="primary",use_container_width=True,disabled=image is None)

if run and image is not None:
    if not MODEL_PATH.exists():
        st.error("Model belum tersedia. Jalankan `python train_model.py` di folder proyek.")
        st.stop()
    with st.spinner("Menganalisis warna kulit pepaya..."):
        features,ratios,crop=extract_features(image)
        bundle=joblib.load(MODEL_PATH)
        model=bundle["model"]
        prediction=model.predict(features)[0]
        probs=model.predict_proba(features)[0]
        confidence=float(probs.max()*100)
    with right:
        st.markdown("### Hasil Klasifikasi")
        if prediction=="Mentah": st.info("🟢 **Pepaya diperkirakan masih mentah**")
        elif prediction=="Matang": st.success("🟡 **Pepaya diperkirakan matang**")
        else: st.warning("🟤 **Pepaya diperkirakan terlalu matang**")
        st.metric("Jenis buah","Pepaya")
        st.metric("Skor keyakinan model",f"{confidence:.1f}%")
        st.caption("Skor keyakinan bukan jaminan akurasi di dunia nyata.")
        prob_df=pd.DataFrame({"Kategori":model.classes_,"Probabilitas (%)":(probs*100).round(2)})
        st.dataframe(prob_df,hide_index=True,use_container_width=True)
    st.divider()
    st.markdown("### Analisis Warna Kulit Pepaya")
    c1,c2=st.columns([1.2,1])
    with c1:
        fig,ax=plt.subplots()
        ax.bar(list(ratios.keys()),list(ratios.values()))
        ax.set_ylabel("Persentase piksel (%)")
        ax.set_title("Komposisi warna area analisis")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        st.markdown("#### Area foto yang dianalisis")
        st.image(crop,use_container_width=True)
        st.dataframe(pd.DataFrame({"Warna":ratios.keys(),"Persentase (%)":[round(v,2) for v in ratios.values()]}),hide_index=True)
    st.markdown("### Kesimpulan")
    st.write(f"Berdasarkan fitur warna pada foto, model memperkirakan pepaya berada pada kategori **{prediction.lower()}**.")
    st.download_button("Unduh hasil klasifikasi (CSV)",prob_df.to_csv(index=False).encode("utf-8"),"hasil_klasifikasi_pepaya.csv","text/csv")

st.divider()
st.markdown("### Cara Kerja Aplikasi")
st.write("OpenCV mengubah foto RGB menjadi HSV dan menghitung ciri warna seperti hijau, kuning, oranye, dan cokelat. Fitur tersebut kemudian diproses oleh model Random Forest untuk memperkirakan tingkat kematangan pepaya.")
st.warning("Catatan akademik: model awal menggunakan data fitur warna sintetis, bukan dataset foto pepaya nyata. Hasil ini hanya prototipe demonstrasi. Untuk hasil yang dapat diandalkan, model perlu dilatih dan diuji dengan banyak foto pepaya asli yang diberi label dengan benar.")
st.caption("Proyek pembelajaran • Python • Streamlit • OpenCV • Scikit-learn")
