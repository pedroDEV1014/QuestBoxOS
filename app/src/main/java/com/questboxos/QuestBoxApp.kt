package com.questboxos

import android.app.Application
import android.util.Log

class QuestBoxApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // Placeholder for global init (crash handlers, perf toggles, etc.)
        Log.i("QuestBoxOS", "QuestBox OS starting")
    }
}
