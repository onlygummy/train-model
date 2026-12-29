# Bonsai Thai LM v3 · Native PQ2_0

[เปิด pretraining.ipynb ใน Google Colab](https://colab.research.google.com/github/onlygummy/train-model/blob/main/pretraining.ipynb)

เลือก GPU แล้วกด **Run all** เพื่อฝึกโมเดลเติมข้อความภาษาไทยจากศูนย์ ใช้ดิสก์ชั่วคราวใน Colab ทั้งหมด ไม่มีการเชื่อม Google Drive หรือส่งน้ำหนักขึ้นบริการอื่น

**ดาวน์โหลดไฟล์ก่อนลบ runtime** เมื่อเครื่องถูกคืนให้ Colab ไฟล์ใน `/content` จะหาย การฝึก 200 ล้าน token อาจใช้เวลาหลาย session

## บันทึกและฝึกต่อ

- ในเครื่องเดิม กด Run all อีกครั้งเพื่อโหลด checkpoint ล่าสุดที่อ่านได้ หากครบเป้าแล้วระบบข้ามการฝึกและสร้างรายงานใหม่
- ระหว่างฝึก เปิดแถบ Files → `/content/bonsai/gpu/exports/` แล้วดาวน์โหลด `bonsai-training.zip` ที่สร้างเสร็จแล้ว ข้ามไฟล์ .partial ปุ่ม Python จะตอบสนองเมื่อ kernel ว่าง
- ในเครื่องใหม่ เลือก GPU อัปโหลด ZIP ที่เชื่อถือได้ของตัวเองเป็น `/content/bonsai-training.zip` ผ่านแถบ Files ก่อน Run all หรือรันถึงเซลล์ตรวจเครื่องแล้วใช้ Upload & Resume ก่อนรันเซลล์ถัดไป เก็บ ZIP ไว้เป็นส่วนตัวเพราะมีข้อมูลฝึกที่ถอดกลับได้
- เก็บ checkpoint ล่าสุด 3 จุดในเครื่อง พร้อมน้ำหนักที่ validation loss ต่ำสุด แพ็ก ZIP เฉพาะจุดล่าสุดกับน้ำหนักที่ดีที่สุด ทุก milestone, 250 updates หรือเมื่อผ่าน 10 นาที ณ จุดจบ update การปิดเครื่องทันทีจะเสียความคืบหน้าหลังจุดบันทึกล่าสุด
- CPU ใช้โฟลเดอร์ `cpu-smoke` แยก เป้าประมาณ 100K token ใช้ทดสอบระบบ ไม่โหลด checkpoint ของ GPU หรือรุ่น v1

## Native GGUF ใน v3

v3 ใช้โครงสร้างและ checkpoint ของ v2 ต่อได้ การเปลี่ยนรุ่นอยู่ที่การส่งออก ถ้ามี `bonsai-training.zip` ที่ฝึกครบแล้วให้อัปโหลดก่อน Run all โดยเลือกประเภทเครื่องเดิม ระบบจะข้าม optimizer updates ที่ทำไปแล้ว

ก่อนเริ่มฝึก ระบบดาวน์โหลด [PrismML llama.cpp รุ่นที่ล็อกไว้](https://github.com/PrismML-Eng/llama.cpp/tree/2529907b136a713bacffb40c31bd2be01ea95c9d) จาก GitHub และคอมไพล์ด้วย Git, CMake, Ninja และ g++ ใน Linux ครั้งแรกใช้เวลาหลายนาที ตรวจ log ได้ที่ `/content/bonsai/runtime/<commit>/build.log` การฝึกใช้ GPU ตามเดิม ส่วนการตรวจ GGUF และ Playground ใช้ PrismML CPU สองเธรดเพื่อให้ผลเทียบกันได้ทั้งสามรูปแบบ ไม่มีการวัด VRAM ของ native backend

- PQ2_0 เป็นรูปแบบเฉพาะของ PrismML ใช้ GGML tensor type 142 และ GGUF file type 141 สำหรับรุ่นนี้ เก็บรหัส 128 ค่ากับ scale FP16 เดิมเป็นกลุ่มละ 34 ไบต์โดยตรง รวม embedding ที่ใช้ร่วมกับ LM head กรณี Q/K จะย้ายแถวและ scale พร้อมกันตามรูปแบบ RoPE ค่า RMSNorm เก็บ F32
- ตรวจไฟล์จำลองด้วยโมเดลที่เพิ่งสร้างก่อนเทรน และตรวจซ้ำกับน้ำหนักที่ดีที่สุดหลังฝึกเสร็จ ทุก tensor ต้องมีชนิด รูปร่าง และข้อมูลถูกต้อง บล็อก PQ2_0 ต้องตรงทุกไบต์และถอดได้ตรงกับน้ำหนักที่ใช้อนุมาน
- หลังฝึกเปรียบเทียบ tokenizer 100 ตัวอย่าง และ logits 32 prompts กับ PyTorch พร้อมเก็บผล greedy 8 token ต่อ prompt สำหรับตรวจความต่าง F32 ใช้ atol และ rtol 0.005 สำหรับแบบบีบอัดกำหนด cosine เฉลี่ยอย่างน้อย 0.98 และ KL เฉลี่ยไม่เกิน 0.05 รายงาน top-1 และ top-5 โดยไม่บังคับให้ข้อความทุกตัวตรงกัน
- เปรียบเทียบค่า cross-entropy กับ F32 บน 4 บล็อกแรกจากชุดทดสอบที่สุ่มแบบกำหนดตำแหน่งคงที่ ยอมให้ต่างไม่เกิน 0.05 nats/token เกณฑ์เหล่านี้เป็นเกณฑ์ตรวจของโครงการ ไม่ใช่การรับรองจาก PrismML
- Benchmark แบบ CPU วัดเวลาจนได้ logits แรกหลัง warmup และความเร็ว decode 16 token ใช้มัธยฐาน 3 รอบ รวมเวลารับส่งกับ process วัดหน่วยความจำสูงสุดจาก VmHWM ของ worker ค่าเหล่านี้ขึ้นกับเครื่องและข้อความ
- หาก build หรือ verification ไม่ผ่าน จะบันทึก `reports/native-error.json` และปิดปุ่ม Native Playground กับ release ของรอบนั้น งานฝึกและชุด PyTorch ยังใช้ได้ แก้สาเหตุแล้ว Run all ในเครื่องเดิม หากมี gguf รุ่นอื่นค้างในหน่วยความจำให้ Restart session โดยเก็บไฟล์ในเครื่องไว้

## ผลลัพธ์ใน exports

| ไฟล์ | การใช้งาน |
|---|---|
| bonsai-release.zip | ชุดหลักเมื่อผ่านการตรวจ มี PQ2_0, README, model card, รายละเอียด runtime, verification.json และ SHA256SUMS |
| bonsai-training.zip | ใช้ฝึกต่อ มีข้อมูลฝึกและสถานะ optimizer สำหรับเก็บส่วนตัว |
| bonsai-pytorch.zip | น้ำหนัก packed, best, tokenizer, config, รายงานและ exports/infer.py |
| bonsai-report.zip | ผลการฝึก ตัวอย่างภาษาไทย รายงาน native และ benchmark ของรอบนี้ |
| bonsai-thai-10m-{F32,Q8_0,PQ2_0}.gguf | ดาวน์โหลดแยกจากปุ่มท้ายโน้ตบุ๊กหลังตรวจผ่าน |

หลังแตก release ใช้ `sha256sum -c SHA256SUMS` แล้วทำตาม README ภายใน ZIP ต้องใช้ runtime ที่รู้จัก PQ2_0 โดยเฉพาะ ไม่รับประกันการเปิดใน Ollama หรือ llama.cpp ทั่วไป สำหรับ PyTorch ให้แตก bonsai-pytorch.zip แล้วใช้ `python exports/infer.py "วันนี้อากาศ"` ด้วย PyTorch และ Transformers ตามรุ่นในโน้ตบุ๊ก

## วิธีฝึกและขอบเขต

- WangchanLION-Curated แบบ streaming ระบุ revision ใน manifest กรองภาษาไทยและข้อความสั้น ใช้ NFC ตัดข้อความซ้ำและข้อความที่ต่างกันแค่ตัวเลขหรือเครื่องหมายด้วยลายนิ้วมือข้อความ วิธีนี้ยังพลาดข้อความที่เขียนใหม่ได้
- แบ่งเอกสารประมาณ 98/1/1 ตามแฮช ฝึก Byte-Level BPE เฉพาะ train ชุดแรกประมาณ 50 MB บน GPU เป้าคำศัพท์ 16,384 ตรวจความถูกต้องของแคชด้วย SHA-256 ก่อนฝึกต่อ เตรียมข้อมูลก่อนเริ่มฝึกครั้งแรกจึงอาจใช้เวลานาน
- Llama 6 ชั้น ขนาด 256, 8 heads, SwiGLU 1024, context 512 ราว 10.44M พารามิเตอร์เมื่อคำศัพท์ครบ ทุกเมทริกซ์รวม embedding และ LM head ที่แชร์กันใช้ ternary QAT ด้วย STE และสเกล FP16 ต่อ 128 ค่า RMSNorm และ activation ยังเป็น floating point
- AdamW, cosine warmup 3%, LR 0.0005 ถึง 0.00005, 16,384 token ต่อ update เลือก micro batch ด้วยการลอง forward/backward ความเร็วช่วง probe เป็นเพียงค่าประเมิน
- จุดตรวจ 100K, 1M, 10M, 50M, 100M และ 200M ปัดขึ้นตาม update เต็ม จำกัดข้อมูลซ้ำสามรอบ หากข้อมูลไม่พอจะจบก่อนเป้า ประเมิน validation/test อย่างละไม่เกิน 128 บล็อก ค่า bits per byte เป็นค่าประมาณ
- น้ำหนัก packed ใช้ 2.125 บิตต่อค่าน้ำหนักเมทริกซ์รวมสเกล รูปแบบภายในโปรเจกต์ อ้างอิงแนวคิดจาก [PrismML](https://github.com/PrismML-Eng/llama.cpp) และ [TriXium](https://github.com/enjoy-digital/trixium)
