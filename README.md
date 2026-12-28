# Bonsai Thai LM

## เปิดใน Google Colab

Repo นี้เป็น Private หาก Colab ยังไม่มีสิทธิ์อ่าน GitHub อาจตอบกลับ 404 แม้คุณเปิดไฟล์ใน GitHub ได้

**เปิดโดยไม่ต้องเชื่อมบัญชี** เปิด [colab.ipynb](./colab.ipynb) บน GitHub แล้วกด **Download raw file** จากนั้นเปิด [Google Colab](https://colab.research.google.com/) เลือก **File → Upload notebook** แล้วเลือกไฟล์ที่ดาวน์โหลด

**เปิดผ่าน GitHub โดยตรง** ไปที่ [แท็บ GitHub ใน Colab](https://colab.research.google.com/github/) เลือก **Include private repos** แล้วอนุญาตด้วยบัญชี GitHub ที่อ่าน repo นี้ได้ จากนั้น [เปิดเทมเพลตใน Google Colab](https://colab.research.google.com/github/onlygummy/train-model/blob/main/colab.ipynb)

## ทดสอบและฝึกโมเดล

ใช้ Transformers LlamaForCausalLM ฝึกโมเดลเติมข้อความจากศูนย์บน WangchanLION-Curated
น้ำหนักจากโน้ตบุ๊กรุ่นแรกใช้กับโครงสร้างใหม่นี้โดยตรงไม่ได้

1. เลือก GPU เช่น T4 และใช้ Run all ด้วย QUICK=True ก่อน (สูงสุด 200 เอกสาร หนึ่ง epoch)
2. ตรวจจำนวน token, validation loss, perplexity, loss.png และตัวอย่างข้อความ โมเดลขนาดเล็กที่ฝึกสั้น ๆ อาจสร้างข้อความซ้ำ
3. เลือก PRESET เป็น tiny, small หรือ medium (context 128, 256, 512 ตามลำดับ) แล้วตั้ง QUICK=False สำหรับ 1,500 เอกสาร 5 epochs ลด BATCH เมื่อหน่วยความจำไม่พอ เพิ่ม ACCUM เพื่อรักษาขนาด batch รวม
4. หากต้องการเก็บงาน ให้ mount Drive ก่อนเซลล์ตั้งค่า และใช้ ROOT = Path('/content/drive/MyDrive/bonsai') จดชื่อโฟลเดอร์ thai-... ที่แสดงไว้ ไฟล์ใน /content อาจหายเมื่อ Colab ปิดเครื่อง
5. ฝึกต่อโดยตั้ง RESUME เป็นพาธเต็มของ thai-... ที่มี checkpoint และใช้ค่าฝึกเดิม EPOCHS คือจำนวนรอบรวม เก็บ checkpoint ทุก 100 steps และรอบสุดท้าย ใช้ PyTorch 2.6 ขึ้นไปสำหรับการโหลด optimizer จาก checkpoint ที่เชื่อถือได้
6. เมื่อฝึกเสร็จแล้ว ตั้ง EXPORT=True และรันสองเซลล์สุดท้ายใน session เดิมเพื่อสร้าง GGUF F32 และ Q8_0 ต้องมี CMake และ C++ compiler การเปรียบเทียบ logits ใช้ตัวอย่างเดียว ควรประเมินคุณภาพหลายข้อความก่อนเผยแพร่

เก็บ best/ สำหรับ inference และเก็บทั้ง run สำหรับฝึกต่อ ระวัง blocks.pt มีข้อมูลฝึกที่ถอดกลับได้ ตรวจสิทธิ์ชุดข้อมูลก่อนแบ่งปัน
หากต้องการทำซ้ำให้กำหนด REVISION เป็น commit ของชุดข้อมูลและบันทึกรุ่น PyTorch กับ GPU ที่ใช้
