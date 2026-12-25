import sys, glob
sys.path.insert(0, "scripts")
import compare_tools as t
from PIL import Image, ImageDraw, ImageFont
def page(lines, font, name):
    f = ImageFont.truetype(font, 34); im = Image.new("RGB", (1400, 90 + 60 * len(lines)), "white"); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((40, 40 + 60 * i), l, font=f, fill="black")
    im.save(name, resolution=200)
hi = glob.glob("/usr/share/fonts/**/NotoSansDevanagari-Regular.ttf", recursive=True)[0]
page(["The quick brown fox jumps over the lazy dog and runs", "away into the deep forest where nobody can find it", "until the morning light returns to the quiet valley."], "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "en.pdf")
page(["भारत एक विशाल देश है और यहाँ अनेक भाषाएँ बोली", "जाती हैं जिनमें हिन्दी सबसे अधिक लोगों द्वारा समझी", "जाती है तथा इसका साहित्य बहुत पुराना है।"], hi, "hi.pdf")
for lang in ("en", "hi"):
    for p in t._ppstructure(lang).predict(lang + ".pdf"):
        r = p.json["res"]
        print("SETTINGS", r["model_settings"])
        print("OCR", lang, r["overall_ocr_res"]["rec_texts"])
        print("BLOCKS", [(b["block_label"], b["block_content"]) for b in r["parsing_res_list"]])
    t._ppstructure.cache_clear()
from paddleocr import PPStructureV3
for p in PPStructureV3(lang="hi", device="cpu", enable_mkldnn=False, use_doc_unwarping=False, use_doc_orientation_classify=False, use_textline_orientation=False).predict("hi.pdf"):
    print("PLAIN", p.json["res"]["overall_ocr_res"]["rec_texts"])
