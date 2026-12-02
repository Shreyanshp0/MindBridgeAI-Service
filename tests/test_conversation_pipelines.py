import unittest

from app.graph import PIPELINES, _assemble_prompts, get_rag_graph, study_planner_graph, wellness_graph


class ConversationPipelineTests(unittest.TestCase):
    def test_pipeline_registry_uses_shared_graph_and_distinct_specs(self):
        self.assertIs(wellness_graph, study_planner_graph)
        self.assertIs(get_rag_graph("WELLNESS"), wellness_graph)
        self.assertIs(get_rag_graph("STUDY_PLANNER"), wellness_graph)
        self.assertNotEqual(
            PIPELINES["wellness_chat"].preferred_category,
            PIPELINES["study_coach_chat"].preferred_category,
        )

        base_state = {
            "question": "Help me prepare",
            "recent_messages": [],
            "personal_context": {
                "moodSummary": "recent stress",
                "studySummary": "two tasks missed",
                "assessmentSummary": '{"learningPreferences":{"wellbeing":{"preferredSupport":["listen"]}}}',
            },
        }
        wellness_prompt, wellness_context = _assemble_prompts(
            {**base_state, "conversation_type": "WELLNESS"}, [], [], False
        )
        study_prompt, study_context = _assemble_prompts(
            {**base_state, "conversation_type": "STUDY_PLANNER"}, [], [], False
        )

        self.assertIn("wellbeing companion", wellness_prompt)
        self.assertIn("academic coach", study_prompt)
        self.assertIn("preferredSupport", wellness_context)
        self.assertIn('"listen"', wellness_context)
        self.assertIn("preferredSupport", study_context)
        self.assertLess(wellness_context.index("moodSummary"), wellness_context.index("studySummary"))
        self.assertLess(study_context.index("studySummary"), study_context.index("moodSummary"))

    def test_unknown_pipeline_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported conversation type"):
            get_rag_graph("OTHER")


if __name__ == "__main__":
    unittest.main()
