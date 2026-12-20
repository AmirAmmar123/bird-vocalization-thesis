import os
import csv
import sys
from pathlib import Path
from google.oauth2 import service_account
from googleapiclient.discovery import build

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.utils.logger import setup_logger

logger = setup_logger("google_drive_extractor")

KEY_FILE = '/home/amir/Thesis/birdnet-google-service/striking-coil-513015-a3-988b405b11b4.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
FOLDER_ID = '1EAJ6ajMV5qVWMeIzrmMvLEyfhJLSyzxM'
DEFAULT_TARGET_DIR = str(REPO_ROOT / 'data' / 'Birds Israel filtered training set')


class DriveDatasetExtractor:
    def __init__(self, key_file, scopes, root_folder_id, target_dir=DEFAULT_TARGET_DIR):
        """
        Initializes the extractor by authenticating with Google Drive and setting up paths.
        """
        self.root_folder_id = root_folder_id
        self.target_dir = target_dir
        
        # Authenticate and build the service ONLY ONCE when the class is instantiated
        logger.info("Authenticating with Google Drive Service Account...")
        creds = service_account.Credentials.from_service_account_file(key_file, scopes=scopes)
        self.service = build('drive', 'v3', credentials=creds)
        
        # Ensure target directory exists
        os.makedirs(self.target_dir, exist_ok=True)
        
    def _get_species_folders(self):
        """
        Private helper method to fetch all species subfolders from the root directory.
        Used by both export functions to prevent code duplication.
        """
        folder_query = f"'{self.root_folder_id}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        folders = []
        page_token = None
        
        while True:
            response = self.service.files().list(
                q=folder_query,
                fields="nextPageToken, files(id, name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                pageToken=page_token
            ).execute()
            
            folders.extend(response.get('files', []))
            page_token = response.get('nextPageToken')
            if not page_token:
                break
                
        # Return alphabetically sorted folders
        return sorted(folders, key=lambda x: x['name'])

    def export_folder_names(self):
        """
        Retrieves folder names and writes them to species_labels.txt.
        """
        output_file = os.path.join(self.target_dir, 'species_labels.txt')
        logger.info("Querying Google Drive for species subfolders...")
        
        folders = self._get_species_folders()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for folder in folders:
                f.write(f"{folder['name']}\n")

        logger.info("Saved %d folder names to %s", len(folders), output_file)

    def export_subfolder_csvs(self):
        """
        Iterates through all species subfolders and generates a CSV of audio files for each.
        """
        logger.info("Fetching species subfolders for CSV generation...")
        folders = self._get_species_folders()
        logger.info("Found %d species folders. Generating CSVs...", len(folders))

        for folder in folders:
            species_name = folder['name']
            folder_id = folder['id']
            
            safe_species_name = species_name.replace('/', '_')
            csv_file_path = os.path.join(self.target_dir, f"{safe_species_name}.csv")
            
            file_query = f"'{folder_id}' in parents and trashed = false"
            audio_files = []
            file_page_token = None
            
            # Pagination for files inside the folder
            while True:
                file_response = self.service.files().list(
                    q=file_query, fields="nextPageToken, files(id, name, mimeType)",
                    supportsAllDrives=True, includeItemsFromAllDrives=True, pageToken=file_page_token
                ).execute()
                
                audio_files.extend(file_response.get('files', []))
                file_page_token = file_response.get('nextPageToken')
                if not file_page_token:
                    break
            
            # Write to CSV
            with open(csv_file_path, mode='w', newline='', encoding='utf-8') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(['File Name', 'File ID', 'MIME Type'])
                for audio in audio_files:
                    writer.writerow([audio.get('name'), audio.get('id'), audio.get('mimeType')])
                    
            logger.debug("Created %s.csv with %d files.", safe_species_name, len(audio_files))

        logger.info("All %d CSV files saved to %s", len(folders), self.target_dir)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder-id', default=FOLDER_ID, help='Google Drive root folder ID')
    ap.add_argument('--target-dir', default=DEFAULT_TARGET_DIR, help='Local output folder for CSV manifests')
    ap.add_argument('--key-file', default=KEY_FILE)
    args = ap.parse_args()

    extractor = DriveDatasetExtractor(
        key_file=args.key_file,
        scopes=SCOPES,
        root_folder_id=args.folder_id,
        target_dir=args.target_dir,
    )
    extractor.export_folder_names()
    extractor.export_subfolder_csvs()