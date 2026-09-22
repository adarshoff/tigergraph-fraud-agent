import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import CaseDetail from "./pages/CaseDetail";
import GraphExplorer from "./pages/GraphExplorer";
import Live from "./pages/Live";
import Memory from "./pages/Memory";
import Queue from "./pages/Queue";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Queue />} />
        <Route path="/case/:caseId" element={<CaseDetail />} />
        <Route path="/graph" element={<GraphExplorer />} />
        <Route path="/live" element={<Live />} />
        <Route path="/memory" element={<Memory />} />
      </Route>
    </Routes>
  );
}
