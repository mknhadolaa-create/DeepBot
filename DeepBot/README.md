# 🤖 DeepBot - Discord AI Bot

بوت ديسكورد يعمل بالذكاء الاصطناعي - مخصص للرفع على discloud

## 📁 الملفات المطلوبة للرفع

- `bot.py` - ملف البوت الرئيسي
- `model.py` - هيكل النموذج
- `kernel.py` - دوال المعالجة
- `generate.py` - توليد النصوص
- `fp8_cast_bf16.py` - تحويل الأوزان
- `convert.py` - تحويل الصيغ
- `config.json` - إعدادات البوت
- `config_671B.json` - إعدادات النموذج
- `requirements.txt` - المكتبات المطلوبة
- `.gitignore` - ملفات التجاهل
- `LICENSE` - رخصة الاستخدام
- `README.md` - هذا الملف

## 🚀 طريقة الرفع على discloud

1. **تعديل التوكن**: افتح ملف `bot.py` وغير السطر 16:
   ```python
   BOT_TOKEN = "ضع_توكن_البوت_هنا"