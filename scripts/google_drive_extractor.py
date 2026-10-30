import os
import csv
from google.oauth2 import service_account
from googleapiclient.discovery import build
from consts import * 

class DriveDatasetExtractor:
    def __init__(self, key_file, scopes, root_folder_id, target_dir='/home/amir/Thesis/bird-vocalization-thesis/data'):
        """
        Initializes the extractor by authenticating with Google Drive and setting up paths.
        """
        self.root_folder_id = root_folder_id
        self.target_dir = target_dir
        
        # Authenticate and build the service ONLY ONCE when the class is instantiated
        print("Authenticating with Google Drive Service Account...")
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
        print("Querying Google Drive for species subfolders...")
        
        folders = self._get_species_folders()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for folder in folders:
                f.write(f"{folder['name']}\n")

        print(f"Success! {len(folders)} folder names printed to:")
        print(output_file)

    def export_subfolder_csvs(self):
        """
        Iterates through all species subfolders and generates a CSV of audio files for each.
        """
        print("Fetching species subfolders for CSV generation...")
        folders = self._get_species_folders()
        print(f"Found {len(folders)} species folders. Generating CSVs...\n")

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
                    
            print(f"Created {safe_species_name}.csv with {len(audio_files)} files.")

        print(f"\nSuccess! All CSV files have been saved to {self.target_dir}")

if __name__ == '__main__':
    # Initialize the class using variables imported from consts.py
    # Note: Ensure you define ROOT_FOLDER_ID in consts.py instead of just FOLDER_ID
    extractor = DriveDatasetExtractor(
        key_file=KEY_FILE, 
        scopes=SCOPES, 
        root_folder_id=FOLDER_ID
    )
    
    # # Run the methods
    # extractor.export_folder_names()
    # extractor.export_subfolder_csvs()