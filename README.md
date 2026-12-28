# Bonsai Thai LM v2

[เปิด colab.ipynb ใน Google Colab](https://colab.research.google.com/github/onlygummy/train-model/blob/main/colab.ipynb)

เลือก GPU แล้วกด **Run all** เพื่อฝึกโมเดลเติมข้อความภาษาไทยจากศูนย์ ใช้ดิสก์ชั่วคราวใน Colab ทั้งหมด ไม่มีการเชื่อม Google Drive หรือส่งน้ำหนักขึ้นบริการอื่น

**ดาวน์โหลดไฟล์ก่อนลบ runtime** เมื่อเครื่องถูกคืนให้ Colab ไฟล์ใน `/content` จะหาย การฝึก 200 ล้าน token อาจใช้เวลาหลาย session

## บันทึกและฝึกต่อ

- ในเครื่องเดิม กด Run all อีกครั้งเพื่อโหลด checkpoint ล่าสุดที่อ่านได้ หากครบเป้าแล้วระบบข้ามการฝึกและสร้างรายงานใหม่
- ระหว่างฝึก เปิดแถบ Files → `/content/bonsai/gpu/exports/` แล้วดาวน์โหลด `bonsai-training.zip` ที่สร้างเสร็จแล้ว ข้ามไฟล์ .partial ปุ่ม Python จะตอบสนองเมื่อ kernel ว่าง
- ในเครื่องใหม่ เลือก GPU อัปโหลด ZIP ที่เชื่อถือได้ของตัวเองเป็น `/content/bonsai-training.zip` ผ่านแถบ Files ก่อน Run all หรือรันถึงเซลล์ตรวจเครื่องแล้วใช้ Upload & Resume ก่อนรันเซลล์ถัดไป เก็บ ZIP ไว้เป็นส่วนตัวเพราะมีข้อมูลฝึกที่ถอดกลับได้
- เก็บ checkpoint ล่าสุด 3 จุดในเครื่อง พร้อมน้ำหนักที่ validation loss ต่ำสุด แพ็ก ZIP เฉพาะจุดล่าสุดกับน้ำหนักที่ดีที่สุด ทุก milestone, 250 updates หรือเมื่อผ่าน 10 นาที ณ จุดจบ update การปิดเครื่องทันทีจะเสียความคืบหน้าหลังจุดบันทึกล่าสุด
- CPU ใช้โฟลเดอร์ `cpu-smoke` แยก เป้าประมาณ 100K token ใช้ทดสอบระบบ ไม่โหลด checkpoint ของ GPU หรือรุ่น v1

## ผลลัพธ์ใน exports

| ไฟล์ | การใช้งาน |
|---|---|
| bonsai-training.zip | สถานะฝึก น้ำหนักหลัก AdamW, scaler, RNG, ตำแหน่งข้อมูลและตาราง LR ที่คำนวณจาก step, tokenizer, manifest, token shards และรายงาน |
| bonsai-release.zip | น้ำหนัก packed, โฟลเดอร์ best สำหรับ Transformers, tokenizer, config, รายงานและ exports/infer.py พร้อม GGUF เมื่อผ่านการตรวจ |
| bonsai-report.zip | กราฟ CSV, JSON, ตัวอย่างภาษาไทย ผล validation/test และสถิติน้ำหนักรายเมทริกซ์ |

หลังแตก release ใช้ Python ที่ติดตั้ง PyTorch, Transformers 5.4.0 และ tokenizers 0.22.1 รัน `python exports/infer.py "วันนี้อากาศ"` สคริปต์ใช้ best ที่ขยายเป็น float แล้ว หากต้องการอ่าน packed ใช้ฟังก์ชัน unpack_weights ในโน้ตบุ๊กกับ LlamaConfig จาก best

## วิธีฝึกและขอบเขต

- WangchanLION-Curated แบบ streaming ระบุ revision ใน manifest กรองภาษาไทยและข้อความสั้น ใช้ NFC ตัดข้อความซ้ำและข้อความที่ต่างกันแค่ตัวเลขหรือเครื่องหมายด้วยลายนิ้วมือข้อความ วิธีนี้ยังพลาดข้อความที่เขียนใหม่ได้
- แบ่งเอกสารประมาณ 98/1/1 ตามแฮช ฝึก Byte-Level BPE เฉพาะ train ชุดแรกประมาณ 50 MB บน GPU เป้าคำศัพท์ 16,384 ตรวจความถูกต้องของแคชด้วย SHA-256 ก่อนฝึกต่อ เตรียมข้อมูลก่อนเริ่มฝึกครั้งแรกจึงอาจใช้เวลานาน
- Llama 6 ชั้น ขนาด 256, 8 heads, SwiGLU 1024, context 512 ราว 10.44M พารามิเตอร์เมื่อคำศัพท์ครบ ทุกเมทริกซ์รวม embedding และ LM head ที่แชร์กันใช้ ternary QAT ด้วย STE และสเกล FP16 ต่อ 128 ค่า RMSNorm และ activation ยังเป็น floating point
- AdamW, cosine warmup 3%, LR 0.0005 ถึง 0.00005, 16,384 token ต่อ update เลือก micro batch ด้วยการลอง forward/backward ความเร็วช่วง probe เป็นเพียงค่าประเมิน
- จุดตรวจ 100K, 1M, 10M, 50M, 100M และ 200M ปัดขึ้นตาม update เต็ม จำกัดข้อมูลซ้ำสามรอบ หากข้อมูลไม่พอจะจบก่อนเป้า ประเมิน validation/test อย่างละไม่เกิน 128 บล็อก ค่า bits per byte เป็นค่าประมาณ
- น้ำหนัก packed ใช้ 2.125 บิตต่อค่าน้ำหนักเมทริกซ์รวมสเกล รูปแบบภายในโปรเจกต์ อ้างอิงแนวคิดจาก [PrismML](https://github.com/PrismML-Eng/llama.cpp) และ [TriXium](https://github.com/enjoy-digital/trixium)
- บน GPU ระบบลอง build llama-cpp-python และตรวจ GGUF F32 กับ logits หนึ่งตัวอย่างก่อนแปลง Q8_0 ขั้นตอนนี้ต้องใช้ CMake และ C++ compiler หากล้มเหลว ZIP หลักยังพร้อมใช้ ทั้งสองรูปแบบเป็นการส่งออกจากน้ำหนักที่ขยายแล้ว ยังไม่มี native ternary GGUF
