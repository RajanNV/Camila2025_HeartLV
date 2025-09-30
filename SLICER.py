import slicer
from slicer.util import mainWindow
from qt import QShortcut, QKeySequence, QTimer

import slicer
from slicer.util import mainWindow
from qt import QShortcut, QKeySequence, QTimer
import sys


def openDataModule():
    import slicer
    slicer.util.selectModule("Data")


shortcut = qt.QShortcut(slicer.util.mainWindow())
shortcut.setKey(qt.QKeySequence("Ctrl+Shift+Z"))
shortcut.connect("activated()", openDataModule)


def switch_to_segmentations():
    slicer.util.selectModule("Segmentations")


shortcut = qt.QShortcut(qt.QKeySequence("Ctrl+Shift+S"), slicer.util.mainWindow())
shortcut.connect("activated()", switch_to_segmentations)
print("✅ Ctrl+Shift+S shortcut is now active for Segmentations module.")


def switch_to_volumes():
    slicer.util.selectModule("Volumes")


try:
    shortcut_volumes = qt.QShortcut(qt.QKeySequence("Ctrl+Shift+D"), slicer.util.mainWindow())
    shortcut_volumes.connect("activated()", switch_to_volumes)
    print("✅ Ctrl+Shift+D shortcut for Volumes module loaded.")
except Exception as e:
    print(f"❌ Failed to create Volumes shortcut: {e}")


def openSegmentEditor():
    import slicer
    slicer.util.selectModule("SegmentEditor")


shortcut = qt.QShortcut(slicer.util.mainWindow())
shortcut.setKey(qt.QKeySequence("Ctrl+D"))
shortcut.connect("activated()", openSegmentEditor)

class AutoRedSegmentationObserver:

    def __init__(self):
        self.observerTag = slicer.mrmlScene.AddObserver(
            slicer.vtkMRMLScene.NodeAddedEvent, self.onNodeAdded)

    def onNodeAdded(self, caller, event):
        QTimer.singleShot(100, self.checkAndSetRed)

    def checkAndSetRed(self):
        for segNode in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            if hasattr(segNode, "_redAlreadySet"):
                continue
            segmentation = segNode.GetSegmentation()
            if segmentation.GetNumberOfSegments() == 0:
                continue
            for i in range(segmentation.GetNumberOfSegments()):
                segmentID = segmentation.GetNthSegmentID(i)
                segment = segmentation.GetSegment(segmentID)
                segment.SetColor(0.7098, 0.1412, 0.1412)
            segNode.GetDisplayNode().Modified()
            segNode._redAlreadySet = True

autoRedObserver = AutoRedSegmentationObserver()