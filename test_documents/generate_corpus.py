"""Synthetic bilingual (TR/EN) test PDF corpus generator for AI Study Assistant.

Generates 8 Turkish PDFs in ``test_documents/tr/`` and 8 equivalent English PDFs
in ``test_documents/en/`` covering short, long, headed, formula-heavy,
header/footer-noisy, insufficient-text, scanned-empty, and corrupted cases.
"""

from __future__ import annotations

from pathlib import Path
import pymupdf


_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


def _resolve_utf8_font() -> str | None:
    """Return an existing TrueType font path supporting Turkish/UTF-8 glyphs."""
    for candidate in _FONT_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return None


def _render_utf8_pdf(path: Path, pages: list[str], fontsize: float = 10.5) -> Path:
    """Render plain-text pages into a compact, UTF-8 clean PDF using PyMuPDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    font_path = _resolve_utf8_font()
    fontname = "custom_utf8" if font_path else "helv"

    for page_text in pages:
        page = doc.new_page(width=595, height=842)
        if font_path:
            page.insert_font(fontname=fontname, fontfile=font_path)
        rect = pymupdf.Rect(50, 50, 545, 792)
        page.insert_textbox(
            rect,
            page_text,
            fontsize=fontsize,
            fontname=fontname,
            align=pymupdf.TEXT_ALIGN_LEFT,
        )

    if font_path:
        doc.subset_fonts()
    doc.save(str(path), garbage=4, deflate=True)
    doc.close()
    return path


def _build_turkish_specs() -> list[tuple[str, list[str]]]:
    """Return (filename, pages) specs for the 8 Turkish test PDFs."""
    p01 = [
        (
            "Makine Öğrenmesi Temelleri: Denetimli Öğrenme\n\n"
            "Denetimli öğrenme, girdi öznitelikleri ile bilinen hedef etiketler arasındaki "
            "ilişkiyi öğrenmeye dayanan bir makine öğrenmesi yaklaşımıdır. Doğrusal regresyon "
            "sürekli sayısal değerleri tahmin ederken, lojistik regresyon ikili veya çok sınıflı "
            "olasılık tahmini yapar.\n\n"
            "Aşırı öğrenmeyi (overfitting) azaltmak için L2 düzenlileştirme (Ridge) kullanılır "
            "ve model genelleme başarısı k-katlı çapraz doğrulama (k-fold cross-validation) "
            "ile ölçülür. Eğitim, doğrulama ve test kümelerinin ayrılması veri sızıntısını "
            "önlemek açısından kritik öneme sahiptir."
        )
    ]

    p02 = [
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 1\n\n"
            "Çok katmanlı algılayıcılar (MLP), doğrusal olmayan aktivasyon fonksiyonları "
            "sayesinde karmaşık karar sınırları öğrenebilir. ReLU (Rectified Linear Unit) "
            "fonksiyonu gradyan sönümlemesi sorununu azaltmada yaygın olarak tercih edilir."
        ),
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 2\n\n"
            "Geri yayılım (backpropagation) algoritması, zincir kuralını kullanarak kayıp "
            "fonksiyonunun her bir ağırlığa göre türevini hesaplar. Bu gradyanlar ağırlık "
            "güncelleme adımında kullanılır."
        ),
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 3\n\n"
            "Adam optimizasyon algoritması, birinci ve ikinci moment tahminlerini birleştirerek "
            "her parametre için uyarlanabilir öğrenme oranları hesaplar. Bu sayede yakınsama "
            "hem hızlı hem kararlı hale gelir."
        ),
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 4\n\n"
            "Katman normalizasyonu (LayerNorm) ve artık bağlantılar (residual connections), "
            "derin mimarilerde eğitimin kararlılığını artırır ve derin katmanlara gradyan "
            "akışını kolaylaştırır."
        ),
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 5\n\n"
            "Öz-dikkat (self-attention) mekanizması, bir dizideki her token'ın diğer tüm "
            "token'larla olan ilişkisini Sorgu (Q), Anahtar (K) ve Değer (V) vektörleri "
            "üzerinden paralel olarak modeller."
        ),
        (
            "Derin Öğrenme ve Yapay Sinir Ağları - Bölüm 6\n\n"
            "Transformer mimarisi, yinelemeli bağlantılar olmadan uzun menzilli bağımlılıkları "
            "öğrenebilir ve büyük dil modellerinin temel yapı taşını oluşturur."
        ),
    ]

    p03 = [
        (
            "Veri Yapıları ve Algoritmalar: Temel Kavramlar\n\n"
            "1. Asimptotik Karmaşıklık (Big-O Notasyonu)\n"
            "Big-O notasyonu, bir algoritmanın girdi boyutu n büyüdükçe çalışma zamanının "
            "veya bellek kullanımının üst sınırını ifade eder.\n\n"
            "2. İkili Arama Ağacı (BST)\n"
            "Her düğümün sol alt ağacındaki değerler düğümden küçük, sağ alt ağacındaki "
            "değerler ise büyüktür. Dengeli ağaçlarda arama işlemi O(log n) sürer.\n\n"
            "3. Graf Arama Algoritmaları\n"
            "Genişlik Öncelikli Arama (BFS), en kısa yolun kenar sayısı cinsinden bulunmasında "
            "kullanılır ve zaman karmaşıklığı O(V + E) şeklindedir. Derinlik Öncelikli Arama "
            "(DFS) ise yığın veya özyineleme ile dalları sonuna kadar keşfeder."
        )
    ]

    p04 = [
        (
            "Optimizasyon ve Matematiksel Formüller\n\n"
            "Doğrusal regresyon problemlerinde Ortalama Karesel Hata (MSE) kayıp fonksiyonu "
            "şu şekilde tanımlanır:\n"
            "L(w) = (1/N) * sum((y_i - (w^T x_i + b))^2)\n\n"
            "Gradyan inişi güncelleme kuralı:\n"
            "w_{t+1} = w_t - eta * grad(L(w_t))\n\n"
            "Ölçeklenmiş Nokta Çarpım Dikkat (Scaled Dot-Product Attention) mekanizması:\n"
            "Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V\n\n"
            "Bu formüller, sürekli optimizasyon ve derin öğrenme modellerinin matematiksel "
            "temelini oluşturur."
        )
    ]

    p05 = [
        (
            f"XYZ ÜNİVERSİTESİ BİLGİSAYAR BİLİMLERİ DERS NOTLARI\n"
            f"Sayfa {i} / 3\n\n"
            + (
                "Dağıtık Sistemlerde Tutarlılık: CAP teoremi, bir dağıtık veri deposunun "
                "aynı anda Tutarlılık (Consistency), Erişilebilirlik (Availability) ve "
                "Bölünme Toleransı (Partition Tolerance) özelliklerinin üçünü birden "
                "garanti edemeyeceğini ifade eder."
                if i == 1
                else (
                    "Raft konsensüs algoritması, lider seçimi ve günlük çoğaltma (log replication) "
                    "aşamalarını ayırarak anlaşılabilir bir mutabakat protokolü sunar."
                    if i == 2
                    else "Paxos protokolü, arızalı ağlarda bile tek bir değer üzerinde güvenli mutabakat sağlar."
                )
            )
            + f"\n\n© 2026 Ders Notları - Gizli Değildir\n- {i} -"
        )
        for i in range(1, 4)
    ]

    p06 = [
        (
            "Kısa Ders Özeti: Yapay zeka sistemleri veri kalitesine, doğru model seçimine ve "
            "düzenli doğrulama süreçlerine bağlı olarak yüksek başarı gösterir."
        )
    ]

    p07 = ["   1   "]

    return [
        ("01_short_lecture_notes.pdf", p01),
        ("02_long_multipage_notes.pdf", p02),
        ("03_headed_and_defined_notes.pdf", p03),
        ("04_formula_lecture_notes.pdf", p04),
        ("05_header_footer_cleanup.pdf", p05),
        ("06_insufficient_text.pdf", p06),
        ("07_scanned_empty_text.pdf", p07),
    ]


def _build_english_specs() -> list[tuple[str, list[str]]]:
    """Return (filename, pages) specs for the 8 English test PDFs."""
    p01 = [
        (
            "Machine Learning Fundamentals: Supervised Learning\n\n"
            "Supervised learning is a machine learning paradigm based on learning a mapping "
            "between input features and known target labels. Linear regression predicts "
            "continuous numerical values, whereas logistic regression estimates binary or "
            "multi-class probabilities.\n\n"
            "To reduce overfitting, L2 regularization (Ridge) is applied, and model "
            "generalization performance is evaluated using k-fold cross-validation. Separating "
            "training, validation, and test splits is critical to prevent data leakage."
        )
    ]

    p02 = [
        (
            "Deep Learning and Neural Networks - Part 1\n\n"
            "Multilayer perceptrons (MLPs) can learn complex decision boundaries thanks to "
            "nonlinear activation functions. The ReLU (Rectified Linear Unit) function is "
            "widely preferred for mitigating the vanishing gradient problem."
        ),
        (
            "Deep Learning and Neural Networks - Part 2\n\n"
            "The backpropagation algorithm uses the chain rule to compute the gradient of "
            "the loss function with respect to each weight. These gradients drive the weight "
            "update step."
        ),
        (
            "Deep Learning and Neural Networks - Part 3\n\n"
            "The Adam optimizer combines first- and second-moment estimates to compute "
            "adaptive learning rates for each parameter, yielding fast and stable convergence."
        ),
        (
            "Deep Learning and Neural Networks - Part 4\n\n"
            "Layer normalization (LayerNorm) and residual connections improve training "
            "stability in deep architectures and facilitate gradient flow to deeper layers."
        ),
        (
            "Deep Learning and Neural Networks - Part 5\n\n"
            "The self-attention mechanism models relationships between every token in a "
            "sequence in parallel through Query (Q), Key (K), and Value (V) vectors."
        ),
        (
            "Deep Learning and Neural Networks - Part 6\n\n"
            "The Transformer architecture captures long-range dependencies without recurrent "
            "connections and forms the foundational building block of large language models."
        ),
    ]

    p03 = [
        (
            "Data Structures and Algorithms: Core Concepts\n\n"
            "1. Asymptotic Complexity (Big-O Notation)\n"
            "Big-O notation expresses the upper bound on an algorithm's runtime or memory "
            "usage as the input size n grows.\n\n"
            "2. Binary Search Tree (BST)\n"
            "Values in each node's left subtree are smaller than the node, and values in the "
            "right subtree are larger. Search takes O(log n) in balanced trees.\n\n"
            "3. Graph Traversal Algorithms\n"
            "Breadth-First Search (BFS) finds shortest paths by edge count with time "
            "complexity O(V + E). Depth-First Search (DFS) explores branches to their deepest "
            "point using a stack or recursion."
        )
    ]

    p04 = [
        (
            "Optimization and Mathematical Formulas\n\n"
            "In linear regression problems, the Mean Squared Error (MSE) loss function is "
            "defined as:\n"
            "L(w) = (1/N) * sum((y_i - (w^T x_i + b))^2)\n\n"
            "Gradient descent update rule:\n"
            "w_{t+1} = w_t - eta * grad(L(w_t))\n\n"
            "Scaled Dot-Product Attention mechanism:\n"
            "Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V\n\n"
            "These formulas form the mathematical foundation of continuous optimization and "
            "deep learning models."
        )
    ]

    p05 = [
        (
            f"XYZ UNIVERSITY COMPUTER SCIENCE LECTURE NOTES\n"
            f"Page {i} / 3\n\n"
            + (
                "Consistency in Distributed Systems: The CAP theorem states that a distributed "
                "data store cannot simultaneously guarantee Consistency, Availability, and "
                "Partition Tolerance."
                if i == 1
                else (
                    "The Raft consensus algorithm separates leader election and log replication "
                    "phases to provide an understandable consensus protocol."
                    if i == 2
                    else "The Paxos protocol guarantees safe consensus on a single value even under network faults."
                )
            )
            + f"\n\n© 2026 Lecture Notes - Public\n- {i} -"
        )
        for i in range(1, 4)
    ]

    p06 = [
        (
            "Brief Study Note: Artificial intelligence systems achieve reliable performance "
            "through high data quality, careful model selection, and systematic validation."
        )
    ]

    p07 = ["   1   "]

    return [
        ("01_short_lecture_notes.pdf", p01),
        ("02_long_multipage_notes.pdf", p02),
        ("03_headed_and_defined_notes.pdf", p03),
        ("04_formula_lecture_notes.pdf", p04),
        ("05_header_footer_cleanup.pdf", p05),
        ("06_insufficient_text.pdf", p06),
        ("07_scanned_empty_text.pdf", p07),
    ]


def _generate_language_corpus(lang_dir: Path, specs: list[tuple[str, list[str]]]) -> list[Path]:
    """Render all 7 valid/edge PDFs plus the corrupted PDF into ``lang_dir``."""
    lang_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for filename, pages in specs:
        generated.append(_render_utf8_pdf(lang_dir / filename, pages))

    corrupted = lang_dir / "08_corrupted_pdf.pdf"
    corrupted.write_bytes(b"%PDF-1.7\ncorrupted-xref-table-for-testing")
    generated.append(corrupted)
    return generated


def generate_test_corpus(output_dir: Path = Path("test_documents")) -> list[Path]:
    """Generate both Turkish (tr/) and English (en/) test PDF corpora."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    generated.extend(_generate_language_corpus(output_dir / "tr", _build_turkish_specs()))
    generated.extend(_generate_language_corpus(output_dir / "en", _build_english_specs()))
    return generated


if __name__ == "__main__":
    files = generate_test_corpus()
    print(f"Generated {len(files)} bilingual test PDF files.")
