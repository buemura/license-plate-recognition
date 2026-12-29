export type RecognitionStatus =
  | "NOT_STARTED"
  | "PENDING"
  | "COMPLETED"
  | "NEEDS_REVIEW"
  | "FAILED";

/** Whether the API accepts a retry for a request in this status. */
export function canReprocess(status: RecognitionStatus): boolean {
  return status === "FAILED" || status === "NEEDS_REVIEW";
}

export interface RecognitionRequest {
  id: string;
  image_url: string;
  plate_number: string | null;
  status: RecognitionStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface RecognitionSubmitResponse {
  request_id: string;
  status: RecognitionStatus;
  created_at: string;
}

export interface RecognitionListResponse {
  items: RecognitionRequest[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}
