# Bonsai Thai LM

[เปิดเทมเพลตใน Google Colab](https://colab.research.google.com/github/onlygummy/train-model/blob/main/colab.ipynb)

## Ternary QAT จากศูนย์

ฝึก LlamaForCausalLM จากน้ำหนักสุ่มบน WangchanLION-Curated ทุกบล็อกใช้ ternary สำหรับ Q/K/V/O และ gate/up/down รวมทั้ง embedding ที่แชร์กับ LM head ส่วน RMSNorm และ activation ใช้ floating point เริ่มด้วย RESUME=None เพราะ checkpoint รุ่นเดิมใช้ฝึกต่อไม่ได้

เลือกกลุ่มละ 128 น้ำหนักตามแนวทาง [PrismML](https://github.com/PrismML-Eng/llama.cpp) และ [TriXium](https://github.com/enjoy-digital/trixium) สำหรับเทมเพลตนี้ใช้ค่าเฉลี่ยสัมบูรณ์เป็นสเกล FP16 ปัดน้ำหนักหารสเกลเป็น −1, 0, +1 และส่ง gradient ผ่าน STE สูตรฝึกนี้เป็นการออกแบบของโปรเจกต์เอง ยังไม่ได้ยืนยันรายละเอียดการฝึกภายในของ Bonsai

- `checkpoint-*/` เก็บน้ำหนักหลักความละเอียดสูงและสถานะฝึก ใช้ผ่าน RESUME ในโน้ตบุ๊กเพื่อให้มีการ quantize ทุก forward
- `ternary.pt` เก็บ 4 รหัสต่อไบต์และสเกลต่อกลุ่ม (2.125 บิตต่อน้ำหนักเมทริกซ์) ใช้ `unpack_weights(run/'ternary.pt', LlamaConfig.from_pretrained(run/'best'))` หลังนิยามฟังก์ชัน
- `best/` เก็บน้ำหนักหลังคูณสเกลในรูป float สำหรับ Transformers และส่งออก GGUF F32/Q8_0 ไฟล์ GGUF นี้ไม่ใช่ PQ2_0 ของ PrismML
- การคำนวณยังใช้ floating point จึงไม่รับประกันการลด VRAM หรือเพิ่มความเร็วระหว่างฝึก

## วิธีใช้

1. เลือก GPU เช่น T4 และใช้ Run all ด้วย QUICK=True ก่อน (สูงสุด 200 เอกสาร หนึ่ง epoch)
2. ตรวจจำนวน token, validation loss, perplexity, loss.png และตัวอย่างข้อความ โมเดลขนาดเล็กที่ฝึกสั้น ๆ อาจสร้างข้อความซ้ำ
3. เลือก PRESET เป็น tiny, small หรือ medium (context 128, 256, 512 ตามลำดับ) แล้วตั้ง QUICK=False สำหรับ 1,500 เอกสาร 5 epochs ลด BATCH เมื่อหน่วยความจำไม่พอ เพิ่ม ACCUM เพื่อรักษาขนาด batch รวม
4. หากต้องการเก็บงาน ให้ mount Drive ก่อนเซลล์ตั้งค่า และใช้ ROOT = Path('/content/drive/MyDrive/bonsai') จดชื่อโฟลเดอร์ thai-... ที่แสดงไว้ ไฟล์ใน /content อาจหายเมื่อ Colab ปิดเครื่อง
5. ฝึกต่อโดยตั้ง RESUME เป็นพาธเต็มของ thai-... ที่มี checkpoint และใช้ค่าฝึกเดิม EPOCHS คือจำนวนรอบรวม เก็บ checkpoint ทุก 100 steps และรอบสุดท้าย ใช้ PyTorch 2.6 ขึ้นไปสำหรับการโหลด optimizer จาก checkpoint ที่เชื่อถือได้
6. เมื่อฝึกเสร็จแล้ว ตั้ง EXPORT=True และรันสองเซลล์สุดท้ายใน session เดิมเพื่อสร้าง GGUF F32 และ Q8_0 ต้องมี CMake และ C++ compiler การเปรียบเทียบ logits ใช้ตัวอย่างเดียว ควรประเมินคุณภาพหลายข้อความก่อนเผยแพร่

เก็บ best/ สำหรับ inference และเก็บทั้ง run สำหรับฝึกต่อ ระวัง blocks.pt มีข้อมูลฝึกที่ถอดกลับได้ ตรวจสิทธิ์ชุดข้อมูลก่อนแบ่งปัน
หากต้องการทำซ้ำให้กำหนด REVISION เป็น commit ของชุดข้อมูลและบันทึกรุ่น PyTorch กับ GPU ที่ใช้
