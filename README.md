# Bonsai Thai LM v3 · Native PQ2_0

[เปิด pretraining.ipynb ใน Google Colab](https://colab.research.google.com/github/onlygummy/train-model/blob/main/pretraining.ipynb)

เลือก GPU แล้วกด **Run all** อนุญาต Google Drive เมื่อ Colab ถาม ระบบจะใช้ `MyDrive/BonsaiThai/` เก็บงานข้าม session และคัดลอกข้อมูลมาอ่านจากดิสก์ Colab ระหว่างฝึก ไม่ต้องกรอกพาธหรือเลือก checkpoint

**ใช้โฟลเดอร์ส่วนตัวที่คุณควบคุมเท่านั้น** ข้อมูลที่ตัดคำแล้วถอดกลับได้ และ runtime จะโหลดไลบรารีที่คอมไพล์ไว้จากแคช SHA-256 ตรวจความเสียหายของไฟล์ได้ แต่ไม่ยืนยันผู้สร้างไฟล์ อย่าเปิดฝึกงานเดียวกันหลายเครื่องพร้อมกัน

## เริ่มครั้งแรกและฝึกต่อ

- ครั้งแรกเตรียม tokenizer และข้อมูลทั้งหมดตามเป้าในเครื่องก่อน จากนั้นเก็บ `tokens.zip` ที่รวม tokenizer, manifest และ train/valid/test shards บน Drive เพียงครั้งเดียวต่อชุด สำหรับ 200 ล้าน token ข้อมูล UInt16 ใช้ประมาณ 400 MB เผื่อพื้นที่เพิ่มสำหรับ checkpoint และผลลัพธ์หลายชุด
- ครั้งต่อไปใช้ GPU แล้ว Run all อีกครั้ง รอข้อความ `Drive cache hit` เมื่อกู้จาก Drive หรือระบบจะใช้ไฟล์ที่ตรวจแล้วในเครื่องเดิม ดู `Resume tokens` เพื่อตรวจจุดฝึกต่อ หากถึงเป้าจะข้าม optimizer updates
- ระบบสำรอง snapshot ลงดิสก์ Colab ที่ milestone ทุก 250 updates หรือเมื่อผ่าน 10 นาที ณ จุดจบ update แล้วอัปโหลดเบื้องหลังเฉพาะ checkpoint, best weights, config และรายงาน เก็บ 3 ชุดล่าสุดต่อการตั้งค่า **รอข้อความ Drive verified · step ก่อนปิดเครื่อง** งานหลังจุดที่ซิงก์สำเร็จอาจหายเมื่อ Colab คืนเครื่อง
- หากไฟล์ล่าสุดเสีย ระบบจะลองจุดก่อนหน้า ถ้า Drive เต็มหรือซิงก์ไม่ได้ ให้เก็บ `/content/bonsai/gpu/exports/bonsai-training.zip` จากแถบ Files ก่อนปิดเครื่อง ZIP ในเครื่องนี้มีข้อมูลฝึกครบ ต่างจาก snapshot บน Drive ที่ใช้แคชร่วมกัน
- นำเข้าจาก v2/v3 โดยอัปโหลด ZIP ส่วนตัวเป็น `/content/bonsai-training.zip` ใน runtime ใหม่ก่อน Run all ใช้ประเภทเครื่องเดิม ระบบเลือก checkpoint ที่ใหม่กว่าเมื่อข้อมูลตรงกัน ถ้าข้อมูลต่างกันจะหยุดเพื่อป้องกันการจับคู่ผิดชุด
- CPU ใช้ `cpu-smoke` แยกจาก GPU สำหรับทดสอบสั้น การใช้งานนอก Colab ที่ไม่มีโมดูล Google Drive จะใช้ดิสก์ในเครื่องเท่านั้น

## โครงสร้าง Google Drive

| ตำแหน่งใต้ MyDrive/BonsaiThai | ข้อมูลที่เก็บ |
|---|---|
| `cache/dataset/<hash>/` | tokens.zip และ index.json สำหรับตรวจความถูกต้อง |
| `cache/runtime/<hash>/` | ไลบรารี PrismML CPU ที่เข้ากันกับเครื่อง ต้องใช้ GitHub เพื่อดึง source และลิงก์ worker ใน runtime ใหม่ |
| `pretraining/bonsai-thai-10m/<profile>/<job>/dataset.json` | revision และ fingerprint ของชุดข้อมูลประจำงาน |
| `pretraining/bonsai-thai-10m/<profile>/<job>/checkpoints/` | ZIP สำหรับกู้สถานะอัตโนมัติ ใช้ร่วมกับแคช dataset |
| `pretraining/bonsai-thai-10m/<profile>/<job>/exports/step-…/` | รายงานและชุด PyTorch รวมถึง Native release และ GGUF เมื่อผ่านการตรวจ |

งานเดิมยึด revision ที่ใช้ครั้งแรก แคชข้อมูลแยกตาม revision, seed, ประเภทเครื่อง, เป้า token, ขนาด update, vocabulary และรุ่นการเตรียมข้อมูล การเปลี่ยนขนาดโมเดลหรือ context ในเครื่องใหม่ใช้ token stream เดิมได้ ผู้พัฒนาต้องเปลี่ยนค่า `preprocessing` ใน recipe เมื่อเปลี่ยนกฎกรองหรือวิธีฝึก tokenizer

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
