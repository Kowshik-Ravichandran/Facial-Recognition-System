import markdown2
from weasyprint import HTML

def main():
    with open('Facial_Recognition_Project_Report.md', 'r') as f:
        md_text = f.read()

    html_content = markdown2.markdown(md_text, extras=['tables', 'fenced-code-blocks'])
    html_page = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            body {{
                font-family: Arial, sans-serif;
                line-height: 1.6;
                margin: 40px;
                color: #333;
            }}
            h1, h2, h3, h4 {{
                color: #2c3e50;
            }}
            code {{
                background-color: #f4f4f4;
                padding: 2px 5px;
                border-radius: 4px;
                font-family: Consolas, monospace;
            }}
            pre {{
                background-color: #f4f4f4;
                padding: 10px;
                border-radius: 5px;
                overflow-x: auto;
            }}
        </style>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    HTML(string=html_page).write_pdf('Facial_Recognition_Project_Report.pdf')
    print("PDF generated successfully.")

if __name__ == '__main__':
    main()
