"""
generate_handbook.py
Generates a synthetic 12-page university student handbook for
Greenfield Institute of Technology (fictional academic demonstration institution).

Workflow:
1. Creates a clean, professionally formatted searchable PDF:
   data/student_handbook_original.pdf
2. Renders each page at 300 DPI as a raster image (no OCR text layer).
3. Combines the 12 raster images into an image-only PDF:
   data/student_handbook_scanned.pdf
4. Programmatically verifies that the scanned PDF has:
   - Exactly 12 pages
   - Zero selectable text characters on every page
   - At least one embedded raster image on every page
"""

from pathlib import Path
import io
import pymupdf as fitz  # PyMuPDF
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ORIGINAL_PDF = DATA_DIR / "student_handbook_original.pdf"
SCANNED_PDF = DATA_DIR / "student_handbook_scanned.pdf"

INSTITUTION_NAME = "Greenfield Institute of Technology"
HEADER_TEXT = "Greenfield Institute of Technology | Student Handbook 2026-2027"
FOOTER_TEXT = "Synthetic Academic Demonstration Document — Greenfield Institute of Technology"

# Repeated non-content boilerplate placed on even pages so Step 2
# (Duplicate Text Removal) can demonstrably detect and remove it.
REPEATED_BOILERPLATE = (
    "IMPORTANT NOTICE: All policies in this handbook are subject to periodic review "
    "by the Academic Senate of Greenfield Institute of Technology. Students are advised "
    "to verify official circulars on the campus noticeboard."
)


HANDBOOK_PAGES = [
    {
        "page": 1,
        "title": "1. University Overview",
        "sections": [
            (
                "Institution Introduction and Academic Notice",
                "Greenfield Institute of Technology (GIT) is a fictional higher education institution "
                "established in 2011 for academic demonstration purposes. This Student Handbook is a "
                "synthetic document created exclusively for classroom evaluation of Retrieval-Augmented "
                "Generation pipelines and does not represent real IIT or government policies. The "
                "university operates across an 85-acre residential campus located in Greenfield City "
                "and serves approximately 4,200 undergraduate and postgraduate students."
            ),
            (
                "Academic Structure and Departments",
                "The institute comprises six academic departments: Computer Science and Engineering, "
                "Electrical and Electronics Engineering, Mechanical Engineering, Civil Engineering, "
                "Applied Sciences, and Humanities and Management. Each academic year consists of two "
                "regular sixteen-week semesters (Autumn Semester from August to December and Spring "
                "Semester from January to May), followed by an optional six-week Summer Term for "
                "approved laboratory projects and backlog clearance."
            ),
            (
                "Student Services and Administrative Office Timings",
                "Administrative offices operate Monday through Friday from 9:00 AM to 5:00 PM, with a "
                "lunch break between 1:00 PM and 1:45 PM. On Saturdays, the Student Helpdesk and "
                "Accounts Counter remain open from 9:30 AM to 1:00 PM. All administrative offices are "
                "closed on Sundays and declared public holidays. Students must carry their official "
                "smart ID card whenever visiting administrative blocks."
            ),
            (
                "Important Campus Contacts",
                "For general queries, contact the Student Helpdesk at helpdesk@greenfieldtech.edu or "
                "extension 101. Academic transcripts and course registration queries are handled by "
                "the Academic Office at extension 204. The Office of the Registrar can be reached at "
                "extension 110, and the Dean of Student Affairs is available at extension 115."
            ),
        ],
    },
    {
        "page": 2,
        "title": "2. Admission and Registration",
        "sections": [
            (
                "Semester Registration Schedule",
                "Every newly admitted and continuing student must complete semester registration in "
                "person or through the Academic Portal within the first 5 working days of the "
                "semester. Registration is considered complete only after tuition and hostel fee "
                "receipts are verified by the Accounts Office and the Faculty Advisor approves the "
                "selected course load."
            ),
            (
                "Required Documents for Admission Verification",
                "First-year students must submit five mandatory documents during initial enrollment: "
                "the official Offer of Admission letter, original Class 12 mark sheet and passing "
                "certificate, a valid government-issued photo ID (Passport or National ID), four "
                "recent passport-size colour photographs, and a signed Medical Fitness Certificate "
                "issued by a registered medical practitioner."
            ),
            (
                "Late Registration Fees and Deadlines",
                "Students who fail to register within the initial 5 working days may apply for late "
                "registration for up to 7 additional working days (up to Working Day 12). A late "
                "registration penalty of Rs. 500 per working day is charged, capped at a maximum "
                "late fee of Rs. 3,500. No regular semester registration is permitted after Working "
                "Day 12 without written approval from the Dean of Academic Affairs."
            ),
            (
                "Course Registration and Add/Drop Policy",
                "Full-time undergraduate students must register for a minimum of 16 credits and a "
                "maximum of 24 credits per regular semester. Students may add or drop elective "
                "courses within 14 calendar days from the start of classes using the Academic Portal. "
                "Core mandatory courses cannot be dropped once semester registration is confirmed."
            ),
        ],
    },
    {
        "page": 3,
        "title": "3. Attendance Policy",
        "sections": [
            (
                "Minimum Attendance Requirement",
                "Regular classroom and laboratory attendance is mandatory at Greenfield Institute of "
                "Technology. Every student must maintain a minimum attendance of 75 percent in each "
                "registered theory course and laboratory course independently. Attendance is computed "
                "from the first scheduled lecture of the semester through the final teaching day."
            ),
            (
                "Medical Exemptions and Condonation Rules",
                "Students facing serious illness, hospitalization, or documented medical emergencies "
                "may receive an attendance relaxation down to 65 percent in affected courses. To "
                "claim medical exemption, the student must submit original medical records endorsed "
                "by the Campus Health Centre Medical Officer within 5 working days of returning to "
                "classes. Requests submitted after the 5-day window are not accepted."
            ),
            (
                "Attendance Shortage Procedures and Examination Eligibility",
                "Monthly attendance summaries are published on the Student Portal on the 1st and "
                "15th of every month. When a student's attendance falls below 75 percent at mid-term, "
                "an automated warning email is sent to both the student and Faculty Advisor. Any "
                "student whose final attendance remains below 75 percent (or below 65 percent with "
                "approved medical condonation) receives an FA (Fail due to Attendance) grade and is "
                "barred from appearing in the End-Semester Examination for that course."
            ),
            (
                "Official Academic Duty Leave",
                "Students representing Greenfield Institute of Technology in approved national "
                "competitions, hackathons, or inter-university sports tournaments may be marked "
                "present for up to 5 teaching days per semester if prior written authorization is "
                "granted by the Head of Department."
            ),
        ],
    },
    {
        "page": 4,
        "title": "4. Examination Regulations",
        "sections": [
            (
                "Examination Structure and Duration",
                "Course evaluation consists of Continuous Assessment (20 percent weightage), a "
                "Mid-Semester Examination of 90 minutes duration (30 percent weightage), and an "
                "End-Semester Examination of 180 minutes (3 hours) duration (50 percent weightage). "
                "Candidates must enter the examination hall at least 15 minutes before the start "
                "time. Late entry is strictly prohibited after 30 minutes from commencement."
            ),
            (
                "Permitted Materials and Prohibited Items",
                "Students must present their valid institute ID card and examination admit card at "
                "the hall entrance. Only blue or black pens, drawing instruments, and "
                "non-programmable scientific calculators are permitted. Mobile phones, smartwatches, "
                "programmable calculators, wireless earbuds, and unauthorized notes are strictly "
                "banned inside the examination hall."
            ),
            (
                "Supplementary Examinations and Re-Evaluation",
                "Students who obtain an F grade in a course (excluding FA grades) may register for "
                "the Supplementary Examination conducted within 30 days of result declaration by "
                "paying an examination fee of Rs. 750 per course. The highest grade awarded through "
                "a supplementary examination is capped at grade C. Students seeking answer-script "
                "re-evaluation must apply within 7 working days of grade publication with a fee of "
                "Rs. 500 per paper, which is refunded if the score changes by 5 percent or more."
            ),
            (
                "Examination Malpractice",
                "Possession of unauthorized material, copying, impersonation, or communication with "
                "other candidates during an examination constitutes malpractice. Invigilators must "
                "confiscate the answer script immediately and submit a written report to the "
                "Examination Disciplinary Committee, which may cancel all papers of that semester."
            ),
        ],
    },
    {
        "page": 5,
        "title": "5. Academic Grading",
        "sections": [
            (
                "Ten-Point Letter Grading Scale",
                "Greenfield Institute of Technology follows an absolute and relative hybrid ten-point "
                "grading system. Letter grades and grade points are assigned as follows: O (Outstanding) "
                "equals 10 points for 90 to 100 marks; A+ (Excellent) equals 9 points for 80 to 89 "
                "marks; A (Very Good) equals 8 points for 70 to 79 marks; B+ (Good) equals 7 points "
                "for 60 to 69 marks; B (Above Average) equals 6 points for 50 to 59 marks; C (Average) "
                "equals 5 points for 45 to 49 marks; P (Pass) equals 4 points for 40 to 44 marks; and "
                "F (Fail) equals 0 points for scores below 40 marks."
            ),
            (
                "SGPA and CGPA Calculations",
                "The Semester Grade Point Average (SGPA) is calculated as the sum of (course credits "
                "multiplied by grade points earned) divided by total registered credits in that "
                "semester. The Cumulative Grade Point Average (CGPA) represents the credit-weighted "
                "average across all completed semesters. Both SGPA and CGPA are reported up to two "
                "decimal places."
            ),
            (
                "Pass Requirements and Backlog Rules",
                "To pass a theory course, a student must secure at least 40 percent aggregate marks "
                "overall AND at least 35 percent marks in the End-Semester Examination independently. "
                "A student may advance to the next academic year with a maximum of 4 active "
                "backlogs. Students carrying 5 or more active backlogs are not promoted until "
                "excess backlogs are cleared."
            ),
            (
                "Academic Probation Policy",
                "Any student whose SGPA or CGPA falls below 5.00 at the end of a semester is placed "
                "on Academic Probation. Probation students are restricted to a maximum course load "
                "of 18 credits and must attend bi-weekly mentoring sessions with their Faculty "
                "Advisor. Two consecutive semesters with SGPA below 4.50 trigger a mandatory "
                "academic review by the Senate."
            ),
        ],
    },
    {
        "page": 6,
        "title": "6. Hostel Regulations",
        "sections": [
            (
                "Hostel Gate Timings and Night Out Passes",
                "All residential students must return to their assigned hostels before the daily gate "
                "closing time. From Monday through Friday, hostel main gates close at 10:30 PM. On "
                "Saturdays and Sundays, hostel gates close at 11:30 PM. Students needing late entry "
                "or an overnight off-campus pass must submit a digital gate pass request on the "
                "Hostel Portal at least 4 hours prior to departure."
            ),
            (
                "Visitor Rules and Parent Accommodation",
                "Day visitors and parents are permitted inside hostel common rooms and reception "
                "lounges only between 9:00 AM and 7:00 PM after registering at the security desk. "
                "Overnight guests are strictly prohibited in student hostel rooms. Visiting parents "
                "may reserve rooms at the Campus Guest House for up to 2 nights at a subsidized "
                "tariff of Rs. 600 per night."
            ),
            (
                "Room Changes and Quiet Hours",
                "Requests for room changes are accepted only during the first 10 calendar days of "
                "each semester through the Chief Warden Office. Unauthorized room swapping between "
                "students attracts a fine of Rs. 2,000 per student. Mandatory hostel quiet hours are "
                "enforced from 11:00 PM to 6:00 AM daily to preserve a calm study environment."
            ),
            (
                "Prohibited Appliances and Penalties",
                "To prevent electrical overload and fire hazards, high-wattage appliances are "
                "banned inside hostel rooms. Prohibited items include induction cooktops, electric "
                "kettles rated above 600 watts, room heaters, electric irons, immersion water "
                "heaters, and personal mini-refrigerators. Possession results in immediate "
                "confiscation plus a fine of Rs. 1,500 for the first violation and Rs. 3,000 for "
                "repeat offenses."
            ),
        ],
    },
    {
        "page": 7,
        "title": "7. Mess and Dining",
        "sections": [
            (
                "Daily Mess Meal Timings",
                "The Central Student Mess serves four fresh meals every day across two dining halls. "
                "Breakfast is served from 7:30 AM to 9:30 AM on Monday through Saturday, and from "
                "8:00 AM to 10:00 AM on Sundays. Lunch is served daily from 12:30 PM to 2:30 PM. "
                "Evening snacks and tea are available from 5:00 PM to 6:00 PM. Dinner is served "
                "every evening from 7:30 PM to 9:30 PM."
            ),
            (
                "Mess Fee and Meal Rebate Eligibility",
                "All hostel residents pay a semester mess advance of Rs. 18,000 at registration. "
                "Students who leave campus for a continuous absence of at least 5 consecutive days "
                "are eligible for a mess rebate refund on unused meals. The rebate application must "
                "be submitted on the Mess Portal at least 48 hours before the start of the absence. "
                "Approved rebates are credited at Rs. 140 per day at the end of the semester, up to "
                "a maximum of 30 rebate days per semester."
            ),
            (
                "Guest Meals and Payment Rules",
                "Students may bring registered campus guests to the dining hall by purchasing "
                "prepaid digital meal coupons at the mess counter. Guest meal rates are Rs. 60 for "
                "breakfast, Rs. 100 for lunch, and Rs. 100 for dinner. Cash payments inside the "
                "dining hall are not accepted; all transactions use the Student Smart Card."
            ),
            (
                "Special Dietary Requests",
                "Students requiring allergen-free, diabetic, or medically prescribed diets must "
                "submit a written recommendation from the Campus Medical Officer to the Mess "
                "Manager at the start of the semester so dedicated meal preparation can be arranged."
            ),
        ],
    },
    {
        "page": 8,
        "title": "8. Scholarships and Financial Aid",
        "sections": [
            (
                "Merit Scholarship Program",
                "Greenfield Institute of Technology awards the Merit Scholarship to the top 5 percent "
                "of students in each academic department based on CGPA. Recipients receive a 50 "
                "percent tuition fee waiver for the following academic year. Applicants must maintain "
                "a minimum CGPA of 8.50, carry zero active backlogs, and have a clean disciplinary "
                "record."
            ),
            (
                "Means-cum-Merit Financial Assistance",
                "The Means-cum-Merit Scholarship provides a 40 percent tuition fee waiver to "
                "students from families with verified annual household income below Rs. 5,00,000. "
                "Applicants must hold a minimum CGPA of 7.00 and must submit an official income "
                "certificate issued by a competent revenue authority along with bank statements."
            ),
            (
                "Sports and Cultural Excellence Grant",
                "Students who win medals at recognized national inter-university sports or cultural "
                "competitions are eligible for the Sports and Cultural Excellence Grant of Rs. 15,000 "
                "per academic year, plus reimbursement of approved competition travel expenses."
            ),
            (
                "Application Timeline, Renewal, and Emergency Welfare Loan",
                "Scholarship applications open annually from August 1 to August 31 on the Financial "
                "Aid Portal. All scholarships are reviewed every year and renewed only if minimum "
                "CGPA and attendance criteria are satisfied. In addition, the institute offers an "
                "interest-free Emergency Student Welfare Loan of up to Rs. 25,000 for urgent family "
                "or medical crises, repayable within 6 months."
            ),
        ],
    },
    {
        "page": 9,
        "title": "9. Library Regulations",
        "sections": [
            (
                "Library Operating Hours",
                "The Central Library is open Monday through Saturday from 8:00 AM to 10:00 PM, and "
                "on Sundays from 10:00 AM to 6:00 PM. During Mid-Semester and End-Semester "
                "examination weeks, the quiet Reading Hall remains open until 12:00 Midnight to "
                "support extended study."
            ),
            (
                "Borrowing Limits and Loan Duration",
                "Undergraduate students may borrow up to 4 books simultaneously for a loan duration "
                "of 14 days. Postgraduate students and research scholars may borrow up to 6 books "
                "for a loan duration of 21 days. Reference books, periodicals, and thesis volumes "
                "are restricted to in-library consultation only. Borrowed books can be renewed online "
                "up to 2 consecutive times provided no other reader has placed a hold."
            ),
            (
                "Overdue Penalties and Lost Book Policy",
                "Late return of borrowed books incurs an overdue fine of Rs. 5 per book per day for "
                "the first 10 days past the due date, increasing to Rs. 10 per book per day from Day "
                "11 onward. If a borrowed book is lost or severely damaged, the borrower must "
                "either replace it with an identical new edition or pay 1.5 times the current "
                "market price plus a Rs. 100 processing fee."
            ),
            (
                "Digital Resources and Remote Access",
                "The library provides 24/7 digital access to IEEE Xplore, ACM Digital Library, and "
                "SpringerLink journals across the campus Wi-Fi network and off-campus via the "
                "official institute VPN using student credentials."
            ),
        ],
    },
    {
        "page": 10,
        "title": "10. Sports and Student Activities",
        "sections": [
            (
                "Student Clubs and Societies",
                "Greenfield Institute of Technology hosts 22 officially registered technical, "
                "cultural, literary, and social-service clubs overseen by the Student Activity "
                "Council. Each student may hold active membership in up to 3 clubs at a time, and "
                "may serve as an executive office bearer in at most 1 club during an academic year."
            ),
            (
                "Sports Complex, Gymnasium, and Swimming Pool Timings",
                "The Indoor Sports Complex and Fitness Gymnasium operate daily from 6:00 AM to 9:00 AM "
                "and from 4:00 PM to 8:30 PM. The Olympic-size campus swimming pool operates "
                "seasonally from April to October between 6:30 AM and 8:30 AM, and between 4:30 PM "
                "and 7:00 PM, and requires passing a mandatory beginner swim safety test."
            ),
            (
                "Sports Equipment Borrowing Rules",
                "Students may borrow badminton rackets, basketballs, footballs, cricket kits, and "
                "table-tennis paddles from the Sports Store counter by depositing their Student ID "
                "card. Borrowed equipment must be returned on the same day before 8:30 PM; failure "
                "to return items on time incurs a late fee of Rs. 100 per day."
            ),
            (
                "Campus Event Permissions",
                "Any club or student group wishing to organize a campus workshop, concert, or "
                "tournament must submit an Event Proposal Form to the Dean of Student Affairs at "
                "least 10 working days in advance. All outdoor sound-amplified student events must "
                "conclude strictly by 9:30 PM."
            ),
        ],
    },
    {
        "page": 11,
        "title": "11. Campus Safety and Medical Services",
        "sections": [
            (
                "Emergency Contacts and 24/7 Security Services",
                "Campus security operates round the clock from the Main Gate Security Control Room. "
                "In any emergency, students should dial internal extension 911 or call the 24/7 "
                "helpline at +91-80-5550-0911. Dedicated campus security patrols monitor hostels, "
                "academic corridors, and walkways every hour, supported by CCTV coverage across all "
                "entry gates and public plazas."
            ),
            (
                "Campus Health Centre and Medical Facilities",
                "The Campus Health Centre, located near Gate 2, is staffed by two full-time medical "
                "officers and nursing staff from 8:00 AM to 8:00 PM every day. A 24/7 campus "
                "ambulance is stationed outside the Health Centre for emergency transfers to "
                "Greenfield City General Hospital, located 3 kilometers away. Basic consultations "
                "and first-aid medications are provided free of charge to enrolled students."
            ),
            (
                "Campus Safety and Traffic Regulations",
                "Displaying the institute ID card is mandatory inside academic buildings and across "
                "campus after 8:00 PM. The campus-wide vehicular speed limit is strictly 20 km/h. "
                "First-year hostel residents are prohibited from keeping motorized two-wheelers on "
                "campus. Tampering with fire extinguishers or smoke detectors attracts an automatic "
                "fine of Rs. 5,000 and disciplinary action."
            ),
            (
                "Zero-Tolerance Anti-Ragging Policy",
                "Greenfield Institute of Technology enforces a strict zero-tolerance policy toward "
                "ragging, harassment, and discrimination. Incidents can be reported confidentially "
                "at any hour through the Anti-Ragging Helpline at extension 999."
            ),
        ],
    },
    {
        "page": 12,
        "title": "12. Leave and Disciplinary Policies",
        "sections": [
            (
                "Leave Application Procedures and Emergency Leave",
                "Students may apply for casual personal leave of up to 5 days per semester via the "
                "Student Portal with prior approval from their Faculty Advisor. Note that approved "
                "casual leave does not waive the 75 percent course attendance requirement. Medical "
                "leave requires Campus Health Centre verification within 5 working days of return. "
                "For bereavement or critical family emergencies, Emergency Family Leave of up to "
                "7 days may be sanctioned directly by the Head of Department."
            ),
            (
                "Student Grievance Redressal Mechanism",
                "Any student with an academic, hostel, or administrative complaint may submit a "
                "formal grievance to the Student Grievance Redressal Committee (SGRC) via the "
                "online portal. The SGRC acknowledges every submission within 3 working days and "
                "issues a written resolution within 15 working days."
            ),
            (
                "Disciplinary Offenses and Consequences",
                "Minor disciplinary offenses—such as repeated noise violations, littering, or minor "
                "property damage—result in a written warning and a monetary fine between Rs. 500 "
                "and Rs. 1,000. Major offenses—including physical assault, substance abuse, theft, "
                "severe ragging, or deliberate cyber intrusion—may lead to fines up to Rs. 10,000, "
                "permanent hostel expulsion, semester suspension, or rustication."
            ),
            (
                "Disciplinary Appeal Process",
                "A student penalized by the Disciplinary Committee has the right to file a written "
                "appeal with the Office of the Director within 7 working days of receiving the "
                "disciplinary order, accompanied by supporting evidence."
            ),
        ],
    },
]


def build_original_pdf(output_path: Path) -> None:
    """Create a cleanly formatted 12-page searchable PDF using ReportLab."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = A4
    margin_x = 22 * mm
    usable_width = page_width - 2 * margin_x

    pdf = canvas.Canvas(str(output_path), pagesize=A4)
    pdf.setTitle("Greenfield Institute of Technology - Student Handbook 2026-2027")
    pdf.setAuthor("Greenfield Institute of Technology (Synthetic Academic Dataset)")

    total_pages = len(HANDBOOK_PAGES)

    for page_data in HANDBOOK_PAGES:
        page_num = page_data["page"]

        # Recurring top header bar (consistent on every page for Step 2 removal)
        pdf.setFont("Helvetica-Bold", 9.5)
        pdf.setFillColor(colors.HexColor("#1E3A5F"))
        pdf.drawString(margin_x, page_height - 16 * mm, HEADER_TEXT)
        pdf.setStrokeColor(colors.HexColor("#CBD5E1"))
        pdf.setLineWidth(0.7)
        pdf.line(margin_x, page_height - 19 * mm, page_width - margin_x, page_height - 19 * mm)

        cursor_y = page_height - 30 * mm

        # Cover banner on Page 1
        if page_num == 1:
            pdf.setFont("Helvetica-Bold", 17)
            pdf.setFillColor(colors.HexColor("#0F172A"))
            pdf.drawString(margin_x, cursor_y, "GREENFIELD INSTITUTE OF TECHNOLOGY")
            cursor_y -= 6.5 * mm
            pdf.setFont("Helvetica", 11)
            pdf.setFillColor(colors.HexColor("#334155"))
            pdf.drawString(margin_x, cursor_y, "Official Student Handbook (2026-2027) — Synthetic Academic Edition")
            cursor_y -= 9 * mm

        # Page main title
        pdf.setFont("Helvetica-Bold", 14)
        pdf.setFillColor(colors.HexColor("#0F172A"))
        pdf.drawString(margin_x, cursor_y, page_data["title"])
        cursor_y -= 8 * mm

        # Sections on the page
        for heading, body in page_data["sections"]:
            pdf.setFont("Helvetica-Bold", 11)
            pdf.setFillColor(colors.HexColor("#1E3A5F"))
            pdf.drawString(margin_x, cursor_y, heading)
            cursor_y -= 5.2 * mm

            pdf.setFont("Helvetica", 10.2)
            pdf.setFillColor(colors.HexColor("#1E293B"))
            wrapped_lines = simpleSplit(body, "Helvetica", 10.2, usable_width)
            for line in wrapped_lines:
                pdf.drawString(margin_x, cursor_y, line)
                cursor_y -= 4.7 * mm
            cursor_y -= 4.2 * mm

        # Add repeated boilerplate notice on even pages for duplicate-removal demo
        if page_num % 2 == 0:
            cursor_y = max(cursor_y, 40 * mm)
            pdf.setFont("Helvetica-Oblique", 9)
            pdf.setFillColor(colors.HexColor("#475569"))
            boilerplate_lines = simpleSplit(REPEATED_BOILERPLATE, "Helvetica-Oblique", 9, usable_width)
            for line in boilerplate_lines:
                pdf.drawString(margin_x, cursor_y, line)
                cursor_y -= 4.2 * mm

        # Recurring footer & visible page number (consistent for Step 2 removal)
        pdf.setStrokeColor(colors.HexColor("#CBD5E1"))
        pdf.setLineWidth(0.7)
        pdf.line(margin_x, 20 * mm, page_width - margin_x, 20 * mm)

        pdf.setFont("Helvetica", 8.5)
        pdf.setFillColor(colors.HexColor("#475569"))
        pdf.drawString(margin_x, 14.5 * mm, FOOTER_TEXT)
        pdf.drawRightString(page_width - margin_x, 14.5 * mm, f"Page {page_num} of {total_pages}")

        pdf.showPage()

    pdf.save()


def render_to_image_only_pdf(original_path: Path, scanned_path: Path, dpi: int = 300) -> None:
    """
    Render every page of the original PDF to a 300 DPI PNG image and combine
    those images into an image-only PDF with NO text layer.
    """
    src_doc = fitz.open(str(original_path))
    scanned_doc = fitz.open()

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page_index in range(len(src_doc)):
        src_page = src_doc[page_index]
        pix = src_page.get_pixmap(matrix=matrix, alpha=False)

        # Convert through Pillow to ensure standard RGB raster PNG bytes
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        # Create a new PDF page with exact A4 point dimensions and insert raster image
        rect = src_page.rect
        new_page = scanned_doc.new_page(width=rect.width, height=rect.height)
        new_page.insert_image(rect, stream=img_bytes)

    scanned_doc.save(str(scanned_path), deflate=True)
    scanned_doc.close()
    src_doc.close()


def verify_scanned_pdf(scanned_path: Path, expected_pages: int = 12) -> dict:
    """
    Programmatically verify that the scanned PDF:
    1. Has exactly 12 pages
    2. Contains ZERO selectable text characters on every page
    3. Contains at least one embedded raster image on every page
    """
    doc = fitz.open(str(scanned_path))
    page_count = len(doc)
    assert page_count == expected_pages, f"Expected {expected_pages} pages, found {page_count}"

    total_text_chars = 0
    total_images = 0

    for idx in range(page_count):
        page = doc[idx]
        text = page.get_text("text").strip()
        images = page.get_images(full=True)
        assert len(text) == 0, f"Page {idx + 1} unexpectedly contains selectable text: {text[:80]}"
        assert len(images) >= 1, f"Page {idx + 1} has no embedded raster image"
        total_text_chars += len(text)
        total_images += len(images)

    doc.close()
    return {
        "pages": page_count,
        "total_text_layer_chars": total_text_chars,
        "total_embedded_images": total_images,
    }


def main() -> None:
    print(f"Generating original handbook PDF -> {ORIGINAL_PDF}")
    build_original_pdf(ORIGINAL_PDF)

    print(f"Rendering 300 DPI image-only scanned PDF -> {SCANNED_PDF}")
    render_to_image_only_pdf(ORIGINAL_PDF, SCANNED_PDF, dpi=300)

    stats = verify_scanned_pdf(SCANNED_PDF, expected_pages=12)
    print(
        f"Verified scanned PDF: pages={stats['pages']}, "
        f"text_layer_chars={stats['total_text_layer_chars']}, "
        f"embedded_images={stats['total_embedded_images']}"
    )


if __name__ == "__main__":
    main()
