import { get } from "./httpClient.js";

const studentPath = (studentId, code, presentation) =>
  `/api/students/${studentId}/courses/${code}/${presentation}`;
const classPath = (code, presentation, classId) =>
  `/api/courses/${code}/${presentation}/classes/${classId}`;

export const predictionApi = {
  // instructorId chỉ truyền khi giảng viên xem thay sinh viên (backend kiểm tra phân công).
  getStudentPrediction: (studentId, code, presentation, cutoffDate, instructorId) =>
    get(`${studentPath(studentId, code, presentation)}/prediction`, {
      cutoff_date: cutoffDate,
      instructor_id: instructorId,
    }),
  getStudentPredictionHistory: (studentId, code, presentation, instructorId) =>
    get(`${studentPath(studentId, code, presentation)}/prediction-history`, {
      instructor_id: instructorId,
    }),

  // Các API của giảng viên cần instructorId để backend kiểm tra phân công.
  getCourseRisk: (instructorId, code, presentation) =>
    get(`/api/courses/${code}/${presentation}/risk`, { instructor_id: instructorId }),
  getClassRisk: (instructorId, code, presentation, classId) =>
    get(`${classPath(code, presentation, classId)}/risk`, { instructor_id: instructorId }),
  getRiskHistory: (instructorId, code, presentation, classId) =>
    get(`${classPath(code, presentation, classId)}/risk-history`, { instructor_id: instructorId }),
};
